"""
SwarmAgent — Orchestration Engine
==================================

This package provides the core orchestration infrastructure for coordinating
multiple AI agents to achieve complex goals.

Main components:

- **SwarmOrchestrator** — Top-level coordinator that manages agents, decomposes
  goals, distributes work, and collects results with retry/fallback.

- **PlannerAgent** — Analyses goals and produces execution plans (DAGs) with
  optimised task ordering and resource estimates.

- **WorkflowEngine** — Executes DAG-based workflows with parallel execution,
  dependency resolution, checkpointing, and rollback.

Quick start::

    from swarm_agent.orchestration import (
        SwarmOrchestrator,
        PlannerAgent,
        AgentCapability,
        WorkflowBuilder,
    )

    orchestrator = SwarmOrchestrator()
    orchestrator.register_agent("worker", my_handler, AgentCapability(...))
    result = await orchestrator.orchestrate("Do something complex")
"""

# -- Workflow Engine ---------------------------------------------------------
from .workflow_engine import (
    # Status enums
    NodeStatus,
    WorkflowStatus,
    # Core data classes
    NodeResult,
    WorkflowNode,
    CheckpointData,
    # Strategies (Strategy pattern)
    ExecutionStrategy,
    ParallelStrategy,
    SequentialStrategy,
    # Builder (Builder pattern)
    WorkflowBuilder,
    # Runtime
    WorkflowInstance,
    # Observer (Observer pattern)
    WorkflowObserver,
    LoggingObserver,
    # Checkpointing
    CheckpointStore,
    # Errors
    WorkflowDeadlockError,
)

# -- Planner Agent -----------------------------------------------------------
from .planner_agent import (
    # Enums
    TaskPriority,
    ResourceKind,
    # Data classes
    ResourceEstimate,
    SubTask,
    ExecutionPlan,
    # Strategies (Strategy pattern)
    PlanningStrategy,
    RuleBasedPlanningStrategy,
    LLMPlanningStrategy,
    # Builder
    PlanBuilder,
    # Agent
    PlannerAgent,
    # Errors
    PlanningError,
)

# -- Swarm Orchestrator ------------------------------------------------------
from .swarm_orchestrator import (
    # Enums
    AgentStatus,
    # Data classes
    AgentCapability,
    AgentHandle,
    OrchestrationResult,
    # Strategies
    TaskDistributionStrategy,
    RoundRobinStrategy,
    LeastLoadedStrategy,
    PriorityAffinityStrategy,
    # Observer
    OrchestratorObserver,
    DefaultOrchestratorObserver,
    # Policies
    RetryPolicy,
    FallbackPolicy,
    # Orchestrator
    SwarmOrchestrator,
    # Errors
    OrchestrationError,
)

__all__ = [
    # workflow_engine
    "NodeStatus",
    "WorkflowStatus",
    "NodeResult",
    "WorkflowNode",
    "CheckpointData",
    "ExecutionStrategy",
    "ParallelStrategy",
    "SequentialStrategy",
    "WorkflowBuilder",
    "WorkflowInstance",
    "WorkflowObserver",
    "LoggingObserver",
    "CheckpointStore",
    "WorkflowDeadlockError",
    # planner_agent
    "TaskPriority",
    "ResourceKind",
    "ResourceEstimate",
    "SubTask",
    "ExecutionPlan",
    "PlanningStrategy",
    "RuleBasedPlanningStrategy",
    "LLMPlanningStrategy",
    "PlanBuilder",
    "PlannerAgent",
    "PlanningError",
    # swarm_orchestrator
    "AgentStatus",
    "AgentCapability",
    "AgentHandle",
    "OrchestrationResult",
    "TaskDistributionStrategy",
    "RoundRobinStrategy",
    "LeastLoadedStrategy",
    "PriorityAffinityStrategy",
    "OrchestratorObserver",
    "DefaultOrchestratorObserver",
    "RetryPolicy",
    "FallbackPolicy",
    "SwarmOrchestrator",
    "OrchestrationError",
]
