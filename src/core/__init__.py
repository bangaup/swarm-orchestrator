"""
SwarmAgent Core
===============

Public API surface for the ``swarm-agent.core`` package.

Import everything you need from here::

    from swarm_agent.core import (
        BaseAgent, AgentRegistry, TaskQueue,
        AgentState, TaskDefinition, AgentMessage, ...
    )
"""

from .agent_state import (
    AgentLifecycle,
    AgentMessage,
    AgentMetrics,
    AgentState,
    MessageType,
    TaskDefinition,
    TaskPriority,
    TaskResult,
    TaskStatus,
)
from .agent_registry import AgentNotFoundError, AgentRegistry
from .base_agent import BaseAgent
from .task_queue import (
    QueueShutdownError,
    TaskNotFoundError,
    TaskQueue,
    TaskQueueError,
)

__all__ = [
    # Base agent
    "BaseAgent",
    # Registry
    "AgentRegistry",
    "AgentNotFoundError",
    # Task queue
    "TaskQueue",
    "TaskQueueError",
    "TaskNotFoundError",
    "QueueShutdownError",
    # Pydantic models
    "AgentState",
    "AgentMetrics",
    "AgentLifecycle",
    "TaskDefinition",
    "TaskStatus",
    "TaskPriority",
    "TaskResult",
    "AgentMessage",
    "MessageType",
]
