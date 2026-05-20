"""
SwarmAgent — Agent State Models

Pydantic models for agent lifecycle state, task definitions, and inter-agent
message types.  Every observable aspect of the system is serialisable so that
snapshots can be persisted or replayed.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class AgentLifecycle(str, Enum):
    """Possible lifecycle stages of an agent."""
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"


class TaskStatus(str, Enum):
    """Status of a task in the queue."""
    PENDING = "pending"
    CLAIMED = "claimed"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRYING = "retrying"
    TIMED_OUT = "timed_out"


class TaskPriority(int, Enum):
    """Priority levels — lower value = higher priority (matching heapq)."""
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4


class MessageType(str, Enum):
    """Categories of inter-agent messages."""
    COMMAND = "command"
    QUERY = "query"
    RESPONSE = "response"
    EVENT = "event"
    HEARTBEAT = "heartbeat"
    ERROR = "error"
    BROADCAST = "broadcast"


# ---------------------------------------------------------------------------
# Core models
# ---------------------------------------------------------------------------

class AgentMetrics(BaseModel):
    """Runtime performance and health metrics for a single agent."""
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_cancelled: int = 0
    total_execution_time_s: float = 0.0
    average_execution_time_s: float = 0.0
    last_heartbeat: datetime | None = None
    error_count: int = 0
    last_error: str | None = None
    uptime_s: float = 0.0
    custom: dict[str, Any] = Field(default_factory=dict)

    def record_success(self, execution_time_s: float) -> None:
        self.tasks_completed += 1
        self.total_execution_time_s += execution_time_s
        count = self.tasks_completed + self.tasks_failed
        self.average_execution_time_s = (
            self.total_execution_time_s / count if count else 0.0
        )

    def record_failure(self, error: str) -> None:
        self.tasks_failed += 1
        self.error_count += 1
        self.last_error = error

    def heartbeat(self) -> None:
        self.last_heartbeat = datetime.now(timezone.utc)


T = TypeVar("T")


class AgentState(BaseModel, Generic[T]):
    """
    Full observable state of an agent.

    Generic over ``T`` so that agents can store a domain-specific context
    payload (e.g. LLM conversation history, database connection state, etc.).
    """
    agent_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    agent_type: str = "base"
    lifecycle: AgentLifecycle = AgentLifecycle.INITIALIZING
    capabilities: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    metrics: AgentMetrics = Field(default_factory=AgentMetrics)
    current_task_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    context: T | None = None

    def touch(self) -> None:
        """Update the ``updated_at`` timestamp to *now*."""
        self.updated_at = datetime.now(timezone.utc)


class TaskDefinition(BaseModel):
    """A unit of work to be executed by an agent."""
    task_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    task_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    priority: TaskPriority = TaskPriority.NORMAL
    status: TaskStatus = TaskStatus.PENDING
    assigned_agent_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    completed_at: datetime | None = None
    deadline: datetime | None = None
    timeout_s: float = 300.0
    max_retries: int = 3
    retry_count: int = 0
    result: dict[str, Any] | None = None
    error: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
            TaskStatus.TIMED_OUT,
        }

    @property
    def can_retry(self) -> bool:
        return self.retry_count < self.max_retries and self.status == TaskStatus.FAILED


class AgentMessage(BaseModel):
    """A message exchanged between agents via the message bus."""
    message_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    message_type: MessageType
    sender_id: str
    receiver_id: str | None = None  # None ⇒ broadcast
    subject: str = ""
    body: dict[str, Any] = Field(default_factory=dict)
    correlation_id: str | None = None
    reply_to: str | None = None
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    ttl_s: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TaskResult(BaseModel):
    """Standardised result envelope returned by agent execute() calls."""
    task_id: str
    agent_id: str
    success: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    execution_time_s: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
