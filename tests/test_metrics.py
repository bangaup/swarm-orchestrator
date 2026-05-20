"""Tests for metrics: counters, gauges, histograms, registry, Prometheus export."""

from __future__ import annotations

import sys
import os
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.monitoring.metrics import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    MetricType,
    _fmt_val,
    _fmt_bucket,
)


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------


def test_counter_inc():
    """Counter increments by default value of 1."""
    c = Counter("requests_total", "Total requests")
    c.inc()
    c.inc()
    samples = c.collect()
    assert len(samples) == 1
    assert samples[0].value == 2.0


def test_counter_inc_custom_value():
    """Counter increments by a custom value."""
    c = Counter("bytes_total", "Total bytes")
    c.inc(100)
    c.inc(250)
    assert c.collect()[0].value == 350.0


def test_counter_negative_raises():
    """Counter.inc() with negative value raises ValueError."""
    c = Counter("errors_total", "Errors")
    with pytest.raises(ValueError, match="non-negative"):
        c.inc(-1)


def test_counter_with_labels():
    """Counter tracks separate values per label combination."""
    c = Counter("http_requests", "Requests", labels=["method", "status"])
    c.inc(method="GET", status="200")
    c.inc(method="GET", status="200")
    c.inc(method="POST", status="201")

    samples = c.collect()
    assert len(samples) == 2

    by_label = {tuple(sorted(s.labels.items())): s.value for s in samples}
    get_200 = by_label.get((("method", "GET"), ("status", "200")))
    post_201 = by_label.get((("method", "POST"), ("status", "201")))
    assert get_200 == 2.0
    assert post_201 == 1.0


# ---------------------------------------------------------------------------
# Gauge
# ---------------------------------------------------------------------------


def test_gauge_set_inc_dec():
    """Gauge supports set, inc, and dec operations."""
    g = Gauge("temperature", "Temperature")
    g.set(20)
    assert g.collect()[0].value == 20.0

    g.inc(5)
    assert g.collect()[0].value == 25.0

    g.dec(10)
    assert g.collect()[0].value == 15.0


def test_gauge_with_labels():
    """Gauge tracks per-label values independently."""
    g = Gauge("queue_depth", "Queue depth", labels=["queue"])
    g.set(10, queue="high")
    g.set(5, queue="low")

    samples = g.collect()
    by_label = {s.labels.get("queue"): s.value for s in samples}
    assert by_label["high"] == 10.0
    assert by_label["low"] == 5.0


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------


def test_histogram_observe():
    """Histogram.observe records values in correct buckets."""
    h = Histogram("latency", "Latency", buckets=[0.1, 0.5, 1.0, float("inf")])
    h.observe(0.05)   # bucket 0.1
    h.observe(0.3)    # bucket 0.5
    h.observe(0.8)    # bucket 1.0
    h.observe(2.0)    # bucket inf

    samples = h.collect()
    # Should have: 4 bucket samples + 1 sum + 1 count = 6
    assert len(samples) == 6

    count_sample = [s for s in samples if s.name == "latency_count"][0]
    assert count_sample.value == 4.0

    sum_sample = [s for s in samples if s.name == "latency_sum"][0]
    assert abs(sum_sample.value - 3.15) < 0.001


def test_histogram_default_buckets():
    """Histogram with default buckets works correctly."""
    h = Histogram("req_duration", "Request duration")
    h.observe(0.001)
    h.observe(5.0)
    h.observe(100.0)

    samples = h.collect()
    count_sample = [s for s in samples if s.name == "req_duration_count"][0]
    assert count_sample.value == 3.0


def test_histogram_time_context_manager():
    """Histogram.time() context manager measures elapsed time."""
    h = Histogram("operation_time", "Op time", buckets=[0.05, 0.1, 0.5, float("inf")])

    with h.time():
        time.sleep(0.02)

    samples = h.collect()
    count_sample = [s for s in samples if s.name == "operation_time_count"][0]
    assert count_sample.value == 1.0

    sum_sample = [s for s in samples if s.name == "operation_time_sum"][0]
    assert sum_sample.value > 0.0


# ---------------------------------------------------------------------------
# CollectorRegistry
# ---------------------------------------------------------------------------


def test_registry_register_and_get():
    """Registry registers and retrieves metrics by name."""
    reg = CollectorRegistry()
    c = Counter("my_counter", "A counter")
    reg.register(c)

    assert reg.get_metric("my_counter") is c
    assert reg.get_metric("nonexistent") is None


def test_registry_duplicate_raises():
    """Registering a metric with a duplicate name raises ValueError."""
    reg = CollectorRegistry()
    reg.register(Counter("dup", "First"))
    with pytest.raises(ValueError, match="already registered"):
        reg.register(Counter("dup", "Second"))


def test_registry_factory_methods():
    """CollectorRegistry factory methods create and register metrics."""
    reg = CollectorRegistry()
    c = reg.counter("c1", "counter")
    g = reg.gauge("g1", "gauge")
    h = reg.histogram("h1", "hist")

    assert isinstance(c, Counter)
    assert isinstance(g, Gauge)
    assert isinstance(h, Histogram)
    assert len(reg.collect()) == 3


def test_registry_unregister():
    """unregister removes a metric from the registry."""
    reg = CollectorRegistry()
    reg.register(Counter("temp", "temporary"))
    assert reg.get_metric("temp") is not None

    reg.unregister("temp")
    assert reg.get_metric("temp") is None


# ---------------------------------------------------------------------------
# Prometheus export
# ---------------------------------------------------------------------------


def test_export_prometheus():
    """export_prometheus produces valid Prometheus text format."""
    reg = CollectorRegistry()
    c = reg.counter("test_total", "Test counter")
    c.inc(42)

    output = reg.export_prometheus()
    assert "# HELP test_total Test counter" in output
    assert "# TYPE test_total counter" in output
    assert "test_total 42" in output


def test_export_prometheus_with_labels():
    """Labeled metrics export correctly in Prometheus format."""
    reg = CollectorRegistry()
    c = reg.counter("req_total", "Requests", labels=["method"])
    c.inc(method="GET")
    c.inc(method="POST")

    output = reg.export_prometheus()
    assert 'method="GET"' in output
    assert 'method="POST"' in output


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_fmt_val():
    """_fmt_val formats special floats correctly."""
    assert _fmt_val(float("inf")) == "+Inf"
    assert _fmt_val(float("-inf")) == "-Inf"
    assert _fmt_val(3.14) == "3.14"


def test_fmt_bucket():
    """_fmt_bucket formats bucket edges correctly."""
    assert _fmt_bucket(float("inf")) == "+Inf"
    assert _fmt_bucket(0.5) == "0.5"


def test_metric_name_validation():
    """Invalid metric names raise ValueError."""
    with pytest.raises(ValueError, match="Invalid metric name"):
        Counter("123bad", "invalid name")

    with pytest.raises(ValueError, match="Invalid metric name"):
        Counter("", "empty name")
