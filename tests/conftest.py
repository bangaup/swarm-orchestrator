"""Shared fixtures for the SwarmAgent test suite."""

from __future__ import annotations

import asyncio
import sys
import os
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

# Ensure the project root is on sys.path so `src` is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.agent_state import (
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
from src.core.base_agent import BaseAgent


# ---------------------------------------------------------------------------
# Concrete test agent
# ---------------------------------------------------------------------------


class DummyAgent(BaseAgent):
    """Minimal concrete agent for testing."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(agent_type="dummy", **kwargs)
        self.plan_calls: list[TaskDefinition] = []
        self.execute_calls: list[TaskDefinition] = []
        self.reflect_calls: list[TaskResult] = []
        self.communicate_calls: list[AgentMessage] = []

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        self.plan_calls.append(task)
        return [{"type": "step", "description": "do something"}]

    async def execute(self, task: TaskDefinition) -> TaskResult:
        self.execute_calls.append(task)
        return TaskResult(
            task_id=task.task_id,
            agent_id=self.agent_id,
            success=True,
            output={"result": "done"},
        )

    async def reflect(self, result: TaskResult) -> dict[str, Any]:
        self.reflect_calls.append(result)
        return {"insight": "ok"}

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        self.communicate_calls.append(message)
        if message.message_type == MessageType.QUERY:
            return AgentMessage(
                message_type=MessageType.RESPONSE,
                sender_id=self.agent_id,
                receiver_id=message.sender_id,
                body={"reply": "ack"},
            )
        return None


class FailingAgent(BaseAgent):
    """Agent whose execute() always raises."""

    def __init__(self, error: Exception | None = None, **kwargs: Any) -> None:
        super().__init__(agent_type="failing", **kwargs)
        self._error = error or RuntimeError("boom")

    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        return []

    async def execute(self, task: TaskDefinition) -> TaskResult:
        raise self._error

    async def reflect(self, result: TaskResult) -> dict[str, Any]:
        return {}

    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        return None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def dummy_agent() -> DummyAgent:
    return DummyAgent(agent_id="test-agent-001", capabilities=["code", "review"])


@pytest.fixture
def failing_agent() -> FailingAgent:
    return FailingAgent(agent_id="fail-agent-001")


@pytest.fixture
def sample_task() -> TaskDefinition:
    return TaskDefinition(
        task_id="task-001",
        task_type="test",
        payload={"input": "hello"},
        priority=TaskPriority.NORMAL,
    )


@pytest.fixture
def sample_message() -> AgentMessage:
    return AgentMessage(
        message_type=MessageType.COMMAND,
        sender_id="sender-001",
        receiver_id="receiver-001",
        body={"action": "ping"},
    )


@pytest.fixture
def mock_provider() -> AsyncMock:
    """A mock LLM provider that returns canned responses."""
    provider = AsyncMock()
    provider.generate.return_value = MagicMock(
        content="mock response",
        model="test-model",
        provider="mock",
        usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    )
    return provider
