"""SwarmAgent — Multi-Agent AI Orchestration System.

A production-grade framework for coordinating heterogeneous AI agents
to decompose, plan, and execute complex goals as parallel workflows.

Subpackages
-----------
- :mod:`core`          — Base agent, registry, task queue, and data models.
- :mod:`agents`        — Specialised agent implementations (researcher, coder, etc.).
- :mod:`orchestration` — Planner, workflow engine, and top-level orchestrator.
- :mod:`communication` — Message bus and inter-agent protocol.
- :mod:`providers`     — LLM provider integrations (OpenAI, Anthropic, Ollama).
- :mod:`memory`        — Shared memory store and persistent state.
- :mod:`monitoring`    — Metrics collection and real-time dashboard.
- :mod:`utils`         — Configuration, logging, and exception hierarchy.

Quick start::

    from swarm_agent import SwarmOrchestrator, SwarmConfig, load_config
    from swarm_agent import setup_logging, get_logger

    config = load_config("config.yaml")
    setup_logging(config.log_level)
    orchestrator = SwarmOrchestrator()
"""

from __future__ import annotations

__version__ = "0.1.0"
__all__ = [
    # Version
    "__version__",
    # --- core ---
    "BaseAgent",
    "AgentRegistry",
    "TaskQueue",
    "AgentState",
    "AgentLifecycle",
    "AgentMetrics",
    "TaskDefinition",
    "TaskStatus",
    "TaskPriority",
    "TaskResult",
    "AgentMessage",
    "MessageType",
    # --- agents ---
    "ResearcherAgent",
    "CoderAgent",
    "ReviewerAgent",
    "ExecutorAgent",
    # --- orchestration ---
    "SwarmOrchestrator",
    "PlannerAgent",
    "WorkflowBuilder",
    "WorkflowInstance",
    "AgentCapability",
    "OrchestrationResult",
    "RetryPolicy",
    "FallbackPolicy",
    "LeastLoadedStrategy",
    "RoundRobinStrategy",
    "PriorityAffinityStrategy",
    # --- communication ---
    "MessageBus",
    "AgentProtocol",
    # --- providers ---
    "BaseProvider",
    "OpenAIProvider",
    "AnthropicProvider",
    "OllamaProvider",
    "Message",
    "ToolDefinition",
    "GenerationResult",
    # --- memory ---
    "SharedMemoryStore",
    "StateStore",
    # --- monitoring ---
    "Dashboard",
    "Counter",
    "Gauge",
    "Histogram",
    # --- utils ---
    "SwarmConfig",
    "ConfigWatcher",
    "load_config",
    "setup_logging",
    "get_logger",
    "set_context",
    "clear_context",
    "set_task_context",
    "SwarmError",
    "AgentError",
    "TaskError",
    "CommunicationError",
    "ProviderError",
]

# ---------------------------------------------------------------------------
# Sub-package imports — each block pulls the public API so that
# ``from swarm_agent import X`` just works.
# ---------------------------------------------------------------------------

# -- core ------------------------------------------------------------------
from .core import (
    AgentLifecycle,
    AgentMessage,
    AgentMetrics,
    AgentNotFoundError,
    AgentRegistry,
    AgentState,
    BaseAgent,
    MessageType,
    QueueShutdownError,
    TaskDefinition,
    TaskNotFoundError,
    TaskPriority,
    TaskQueue,
    TaskQueueError,
    TaskResult,
    TaskStatus,
)

# -- agents ----------------------------------------------------------------
from .agents import (
    CoderAgent,
    ExecutorAgent,
    ResearcherAgent,
    ReviewerAgent,
)

# -- orchestration ---------------------------------------------------------
from .orchestration import (
    AgentCapability,
    AgentHandle,
    AgentStatus,
    CheckpointStore,
    DefaultOrchestratorObserver,
    ExecutionPlan,
    FallbackPolicy,
    LeastLoadedStrategy,
    LoggingObserver,
    OrchestrationError,
    OrchestrationResult,
    OrchestratorObserver,
    PlannerAgent,
    PlanningError,
    PlanningStrategy,
    PriorityAffinityStrategy,
    RetryPolicy,
    RoundRobinStrategy,
    SwarmOrchestrator,
    TaskDistributionStrategy,
    WorkflowBuilder,
    WorkflowDeadlockError,
    WorkflowInstance,
    WorkflowObserver,
    WorkflowStatus,
)

# -- communication ---------------------------------------------------------
from .communication import (
    AgentGroup,
    AgentProtocol,
    DeadLetter,
    DeliveryAttempt,
    DeliveryHandler,
    MessageBus,
    MessageFilter,
    deserialize_message,
    from_wire,
    serialize_message,
    to_wire,
)

# -- providers -------------------------------------------------------------
from .providers import (
    AnthropicProvider,
    BaseProvider,
    EmbeddingResult,
    GenerationResult,
    Message,
    OllamaProvider,
    OpenAIProvider,
    RateLimitConfig,
    RateLimitError,
    RateLimiter,
    RetryConfig,
    ToolDefinition,
)

# -- memory ----------------------------------------------------------------
from .memory import (
    ChangeAction,
    ChangeEvent,
    Checkpoint,
    JSONFileBackend,
    MemoryBackend,
    SharedMemoryStore,
    StateBackend,
    StateStore,
)

# -- monitoring ------------------------------------------------------------
from .monitoring import (
    AGENTS_ACTIVE,
    DEFAULT_BUCKETS,
    MESSAGES_TOTAL,
    REGISTRY,
    SYSTEM_CPU,
    SYSTEM_MEMORY,
    TASK_DURATION,
    TASKS_TOTAL,
    CollectorRegistry,
    Counter,
    Dashboard,
    Gauge,
    Histogram,
    Metric,
    MetricType,
    TaskProgress,
)

# -- utils -----------------------------------------------------------------
from .utils import (
    AgentError,
    CommunicationError,
    ConfigWatcher,
    JSONFormatter,
    ProviderError,
    SwarmConfig,
    SwarmError,
    TaskError,
    clear_context,
    get_logger,
    load_config,
    set_context,
    set_task_context,
    setup_logging,
)
