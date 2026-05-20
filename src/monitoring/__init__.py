"""
SwarmAgent Monitoring Subsystem.

Provides:
- **Metrics collection**: counters, gauges, histograms with Prometheus export.
- **Real-time dashboard**: aiohttp web UI with WebSocket live updates.

Quick start::

    from monitoring import (
        Dashboard,
        CollectorRegistry,
        Counter, Gauge, Histogram,
        AGENTS_ACTIVE, TASKS_TOTAL, TASK_DURATION,
        MESSAGES_TOTAL, SYSTEM_CPU, SYSTEM_MEMORY,
        AgentStatus, TaskProgress,
    )

    # Use pre-built metrics
    AGENTS_ACTIVE.set(3)
    TASKS_TOTAL.inc(status="completed")

    # Start the dashboard
    dashboard = Dashboard()
    await dashboard.start()
"""

from .metrics import (
    # Core classes
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Metric,
    MetricType,
    # Default registry
    REGISTRY,
    # Pre-built metrics
    AGENTS_ACTIVE,
    MESSAGES_TOTAL,
    SYSTEM_CPU,
    SYSTEM_MEMORY,
    TASK_DURATION,
    TASKS_TOTAL,
    # Constants
    DEFAULT_BUCKETS,
)
from .dashboard import (
    AgentStatus,
    Dashboard,
    TaskProgress,
)

__all__ = [
    # Core classes
    "CollectorRegistry",
    "Counter",
    "Gauge",
    "Histogram",
    "Metric",
    "MetricType",
    # Default registry
    "REGISTRY",
    # Pre-built metrics
    "AGENTS_ACTIVE",
    "MESSAGES_TOTAL",
    "SYSTEM_CPU",
    "SYSTEM_MEMORY",
    "TASK_DURATION",
    "TASKS_TOTAL",
    # Constants
    "DEFAULT_BUCKETS",
    # Dashboard
    "AgentStatus",
    "Dashboard",
    "TaskProgress",
]
