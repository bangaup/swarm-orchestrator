"""
Metrics collection and Prometheus-compatible export.

Provides counters, gauges, and histograms for tracking agent performance,
task throughput, latency, and system health. Supports both programmatic
access and HTTP export in Prometheus exposition format.
"""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Sequence


class MetricType(Enum):
    """Supported Prometheus metric types."""
    COUNTER = auto()
    GAUGE = auto()
    HISTOGRAM = auto()
    SUMMARY = auto()


# ---------------------------------------------------------------------------
# Base metric
# ---------------------------------------------------------------------------

class Metric(ABC):
    """Abstract base for all metric types."""

    def __init__(
        self,
        name: str,
        description: str,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        if not name or not name.isidentifier():
            raise ValueError(f"Invalid metric name: {name!r}")
        self.name = name
        self.description = description
        self.label_names: tuple[str, ...] = tuple(labels or ())
        self._lock = threading.Lock()

    @property
    @abstractmethod
    def metric_type(self) -> MetricType:
        ...

    @abstractmethod
    def collect(self) -> List[_RawSample]:
        """Return current samples for exposition."""
        ...

    def _label_key(self, label_values: tuple[str, ...]) -> str:
        return "|".join(label_values)


@dataclass
class _RawSample:
    """A single exposition-ready sample."""
    name: str
    labels: Dict[str, str]
    value: float
    timestamp: Optional[float] = None


# ---------------------------------------------------------------------------
# Counter
# ---------------------------------------------------------------------------

class Counter(Metric):
    """Monotonically increasing counter.

    Args:
        name: Metric name (must be valid identifier).
        description: Human-readable help text.
        labels: Optional label dimensions.
    """

    def __init__(
        self,
        name: str,
        description: str,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(name, description, labels)
        self._values: Dict[str, float] = defaultdict(float)

    @property
    def metric_type(self) -> MetricType:
        return MetricType.COUNTER

    def inc(self, value: float = 1.0, **label_kwargs: str) -> None:
        """Increment counter by *value* (must be >= 0)."""
        if value < 0:
            raise ValueError("Counter can only be incremented by non-negative values")
        key = self._label_key(tuple(label_kwargs.get(k, "") for k in self.label_names))
        with self._lock:
            self._values[key] += value

    def collect(self) -> List[_RawSample]:
        with self._lock:
            return [
                _RawSample(
                    name=self.name,
                    labels=dict(zip(self.label_names, key.split("|"))) if key else {},
                    value=val,
                )
                for key, val in self._values.items()
            ]


# ---------------------------------------------------------------------------
# Gauge
# ---------------------------------------------------------------------------

class Gauge(Metric):
    """A value that can go up and down.

    Args:
        name: Metric name.
        description: Human-readable help text.
        labels: Optional label dimensions.
    """

    def __init__(
        self,
        name: str,
        description: str,
        labels: Optional[Sequence[str]] = None,
    ) -> None:
        super().__init__(name, description, labels)
        self._values: Dict[str, float] = defaultdict(float)

    @property
    def metric_type(self) -> MetricType:
        return MetricType.GAUGE

    def set(self, value: float, **label_kwargs: str) -> None:
        """Set gauge to an absolute *value*."""
        key = self._label_key(tuple(label_kwargs.get(k, "") for k in self.label_names))
        with self._lock:
            self._values[key] = value

    def inc(self, value: float = 1.0, **label_kwargs: str) -> None:
        """Increment gauge by *value*."""
        key = self._label_key(tuple(label_kwargs.get(k, "") for k in self.label_names))
        with self._lock:
            self._values[key] += value

    def dec(self, value: float = 1.0, **label_kwargs: str) -> None:
        """Decrement gauge by *value*."""
        key = self._label_key(tuple(label_kwargs.get(k, "") for k in self.label_names))
        with self._lock:
            self._values[key] -= value

    def collect(self) -> List[_RawSample]:
        with self._lock:
            return [
                _RawSample(
                    name=self.name,
                    labels=dict(zip(self.label_names, key.split("|"))) if key else {},
                    value=val,
                )
                for key, val in self._values.items()
            ]


# ---------------------------------------------------------------------------
# Histogram
# ---------------------------------------------------------------------------

# Default bucket boundaries (seconds), suitable for task latencies.
DEFAULT_BUCKETS: tuple[float, ...] = (
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1,
    0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, float("inf"),
)


@dataclass
class _HistogramState:
    """Per-label-set state for a histogram."""
    buckets: Dict[float, int] = field(default_factory=lambda: {b: 0 for b in DEFAULT_BUCKETS})
    sum: float = 0.0
    count: int = 0


class Histogram(Metric):
    """Distribution of observed values, bucketed for quantile estimation.

    Args:
        name: Metric name.
        description: Human-readable help text.
        labels: Optional label dimensions.
        buckets: Bucket upper-boundaries (``float("inf")`` is appended automatically).
    """

    def __init__(
        self,
        name: str,
        description: str,
        labels: Optional[Sequence[str]] = None,
        buckets: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__(name, description, labels)
        raw = list(buckets) if buckets else list(DEFAULT_BUCKETS)
        if float("inf") not in raw:
            raw.append(float("inf"))
        self._bucket_edges: tuple[float, ...] = tuple(sorted(raw))
        self._states: Dict[str, _HistogramState] = defaultdict(_HistogramState)
        # Patch the default factory so new states get correct bucket keys
        self._default_state = lambda: _HistogramState(
            buckets={b: 0 for b in self._bucket_edges}
        )

    @property
    def metric_type(self) -> MetricType:
        return MetricType.HISTOGRAM

    def observe(self, value: float, **label_kwargs: str) -> None:
        """Record an observation of *value*."""
        key = self._label_key(tuple(label_kwargs.get(k, "") for k in self.label_names))
        with self._lock:
            state = self._states.get(key)
            if state is None:
                state = self._default_state()
                self._states[key] = state
            state.count += 1
            state.sum += value
            for edge in self._bucket_edges:
                if value <= edge:
                    state.buckets[edge] += 1

    def collect(self) -> List[_RawSample]:
        samples: List[_RawSample] = []
        with self._lock:
            for key, state in self._states.items():
                labels = dict(zip(self.label_names, key.split("|"))) if key else {}
                cumulative = 0
                for edge in self._bucket_edges:
                    cumulative += state.buckets[edge]
                    lbl = {**labels, "le": _fmt_bucket(edge)}
                    samples.append(_RawSample(f"{self.name}_bucket", lbl, float(cumulative)))
                samples.append(_RawSample(f"{self.name}_sum", dict(labels), state.sum))
                samples.append(_RawSample(f"{self.name}_count", dict(labels), float(state.count)))
        return samples

    def time(self, **label_kwargs: str) -> "_HistogramTimer":
        """Context manager / decorator that measures elapsed wall-clock time."""
        return _HistogramTimer(self, label_kwargs)


class _HistogramTimer:
    """Helper returned by :meth:`Histogram.time`."""

    __slots__ = ("_hist", "_kwargs", "_start")

    def __init__(self, hist: Histogram, kwargs: Dict[str, str]) -> None:
        self._hist = hist
        self._kwargs = kwargs
        self._start: float = 0.0

    def __enter__(self) -> _HistogramTimer:
        self._start = time.monotonic()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._hist.observe(time.monotonic() - self._start, **self._kwargs)

    async def __aenter__(self) -> _HistogramTimer:
        self._start = time.monotonic()
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        self._hist.observe(time.monotonic() - self._start, **self._kwargs)


# ---------------------------------------------------------------------------
# Registry – collects all metrics in one place
# ---------------------------------------------------------------------------

class CollectorRegistry:
    """Thread-safe registry that holds all registered metrics.

    A default global registry is available at :data:`REGISTRY`.
    """

    def __init__(self) -> None:
        self._metrics: Dict[str, Metric] = {}
        self._lock = threading.Lock()

    def register(self, metric: Metric) -> Metric:
        """Register *metric* and return it (allows use as factory)."""
        with self._lock:
            if metric.name in self._metrics:
                raise ValueError(f"Metric {metric.name!r} already registered")
            self._metrics[metric.name] = metric
        return metric

    def unregister(self, name: str) -> None:
        """Remove metric by name."""
        with self._lock:
            self._metrics.pop(name, None)

    def counter(self, name: str, description: str, labels: Optional[Sequence[str]] = None) -> Counter:
        """Create, register, and return a :class:`Counter`."""
        return self.register(Counter(name, description, labels))  # type: ignore[return-value]

    def gauge(self, name: str, description: str, labels: Optional[Sequence[str]] = None) -> Gauge:
        """Create, register, and return a :class:`Gauge`."""
        return self.register(Gauge(name, description, labels))  # type: ignore[return-value]

    def histogram(
        self,
        name: str,
        description: str,
        labels: Optional[Sequence[str]] = None,
        buckets: Optional[Sequence[float]] = None,
    ) -> Histogram:
        """Create, register, and return a :class:`Histogram`."""
        return self.register(Histogram(name, description, labels, buckets))  # type: ignore[return-value]

    def collect(self) -> List[Metric]:
        """Return a snapshot of all registered metrics."""
        with self._lock:
            return list(self._metrics.values())

    def export_prometheus(self) -> str:
        """Render all metrics in Prometheus text exposition format."""
        lines: List[str] = []
        for metric in self.collect():
            lines.append(f"# HELP {metric.name} {metric.description}")
            lines.append(f"# TYPE {metric.name} {_prom_type(metric.metric_type)}")
            for sample in metric.collect():
                label_str = ""
                if sample.labels:
                    parts = [f'{k}="{_escape(v)}"' for k, v in sorted(sample.labels.items())]
                    label_str = "{" + ",".join(parts) + "}"
                lines.append(f"{sample.name}{label_str} {_fmt_val(sample.value)}")
        return "\n".join(lines) + "\n"

    def get_metric(self, name: str) -> Optional[Metric]:
        """Look up a metric by name."""
        with self._lock:
            return self._metrics.get(name)


# Default global registry
REGISTRY = CollectorRegistry()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

_PROM_TYPES = {
    MetricType.COUNTER: "counter",
    MetricType.GAUGE: "gauge",
    MetricType.HISTOGRAM: "histogram",
    MetricType.SUMMARY: "summary",
}


def _prom_type(mt: MetricType) -> str:
    return _PROM_TYPES[mt]


def _escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _fmt_val(v: float) -> str:
    if v == float("inf"):
        return "+Inf"
    if v == float("-inf"):
        return "-Inf"
    return f"{v:.15g}"


def _fmt_bucket(edge: float) -> str:
    if edge == float("inf"):
        return "+Inf"
    return f"{edge:.15g}"


# ---------------------------------------------------------------------------
# Pre-built SwarmAgent metrics (created on import, registered in REGISTRY)
# ---------------------------------------------------------------------------

AGENTS_ACTIVE = REGISTRY.gauge(
    "swarm_agents_active",
    "Number of currently active agents",
)

TASKS_TOTAL = REGISTRY.counter(
    "swarm_tasks_total",
    "Total tasks submitted",
    labels=["agent_id", "status"],
)

TASK_DURATION = REGISTRY.histogram(
    "swarm_task_duration_seconds",
    "Task execution duration in seconds",
    labels=["agent_id"],
)

MESSAGES_TOTAL = REGISTRY.counter(
    "swarm_messages_total",
    "Total inter-agent messages",
    labels=["type"],
)

SYSTEM_CPU = REGISTRY.gauge(
    "swarm_system_cpu_percent",
    "Current system CPU utilisation percentage",
)

SYSTEM_MEMORY = REGISTRY.gauge(
    "swarm_system_memory_bytes",
    "Current process memory usage in bytes",
)
