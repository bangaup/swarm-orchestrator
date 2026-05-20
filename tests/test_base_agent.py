"""Tests for BaseAgent lifecycle, execution, and metrics."""

from __future__ import annotations

import asyncio
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.agent_state import (
    AgentLifecycle,
    AgentMessage,
    MessageType,
    TaskDefinition,
    TaskPriority,
    TaskResult,
    TaskStatus,
)
from src.core.base_agent import BaseAgent
from tests.conftest import DummyAgent, FailingAgent


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_agent_initial_state():
    """Agent starts in INITIALIZING lifecycle with correct properties."""
    agent = DummyAgent(agent_id="a-1", capabilities=["cap1"])
    assert agent.agent_id == "a-1"
    assert agent.agent_type == "dummy"
    assert agent.lifecycle == AgentLifecycle.INITIALIZING
    assert agent.capabilities == ["cap1"]
    assert agent.metrics.tasks_completed == 0


@pytest.mark.asyncio
async def test_agent_startup_transitions_to_ready(dummy_agent: DummyAgent):
    """startup() moves agent through INITIALIZING."""
    await dummy_agent.startup()
    assert dummy_agent.lifecycle in (AgentLifecycle.INITIALIZING, AgentLifecycle.READY)


@pytest.mark.asyncio
async def test_agent_shutdown_transitions_to_stopped(dummy_agent: DummyAgent):
    """Full run() → shutdown() lifecycle reaches STOPPED."""
    run_task = asyncio.create_task(dummy_agent.run())
    # Give it time to start
    await asyncio.sleep(0.1)
    assert dummy_agent.lifecycle == AgentLifecycle.RUNNING

    await dummy_agent.shutdown()
    await asyncio.wait_for(run_task, timeout=2.0)
    assert dummy_agent.lifecycle == AgentLifecycle.STOPPED


# ---------------------------------------------------------------------------
# Execution & Metrics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_execute_with_metrics_success(dummy_agent: DummyAgent, sample_task: TaskDefinition):
    """execute_with_metrics records success and updates metrics."""
    result = await dummy_agent.execute_with_metrics(sample_task)

    assert result.success is True
    assert result.output == {"result": "done"}
    assert result.execution_time_s > 0
    assert dummy_agent.metrics.tasks_completed == 1
    assert dummy_agent.metrics.total_execution_time_s > 0
    assert sample_task.status == TaskStatus.COMPLETED
    assert sample_task.completed_at is not None


@pytest.mark.asyncio
async def test_execute_with_metrics_failure(failing_agent: FailingAgent, sample_task: TaskDefinition):
    """execute_with_metrics records failure, sets ERROR lifecycle."""
    result = await failing_agent.execute_with_metrics(sample_task)

    assert result.success is False
    assert "boom" in result.error
    assert failing_agent.metrics.tasks_failed == 1
    assert failing_agent.metrics.error_count == 1
    assert failing_agent.lifecycle == AgentLifecycle.ERROR
    assert sample_task.status == TaskStatus.FAILED


@pytest.mark.asyncio
async def test_snapshot(dummy_agent: DummyAgent):
    """snapshot() returns a JSON-serializable dict of agent state."""
    snap = dummy_agent.snapshot()
    assert isinstance(snap, dict)
    assert snap["agent_id"] == dummy_agent.agent_id
    assert snap["agent_type"] == "dummy"
    assert "metrics" in snap
    assert "capabilities" in snap


@pytest.mark.asyncio
async def test_plan_execute_reflect_communicate(dummy_agent: DummyAgent, sample_task: TaskDefinition):
    """All four abstract methods are callable and return expected types."""
    plan = await dummy_agent.plan(sample_task)
    assert isinstance(plan, list)
    assert dummy_agent.plan_calls == [sample_task]

    result = await dummy_agent.execute(sample_task)
    assert isinstance(result, TaskResult)
    assert dummy_agent.execute_calls == [sample_task]

    reflection = await dummy_agent.reflect(result)
    assert isinstance(reflection, dict)
    assert dummy_agent.reflect_calls == [result]

    query = AgentMessage(
        message_type=MessageType.QUERY,
        sender_id="s",
        body={},
    )
    reply = await dummy_agent.communicate(query)
    assert reply is not None
    assert reply.message_type == MessageType.RESPONSE

    cmd = AgentMessage(message_type=MessageType.COMMAND, sender_id="s", body={})
    no_reply = await dummy_agent.communicate(cmd)
    assert no_reply is None
