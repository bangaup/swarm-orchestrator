"""Tests for SwarmOrchestrator: orchestration, task distribution, failure handling."""

from __future__ import annotations

import asyncio
import sys
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.orchestration.planner_agent import ExecutionPlan, SubTask, TaskPriority
from src.orchestration.swarm_orchestrator import (
    AgentCapability,
    AgentHandle,
    AgentStatus,
    LeastLoadedStrategy,
    OrchestrationError,
    RetryPolicy,
    RoundRobinStrategy,
    SwarmOrchestrator,
    WorkflowStatus,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_subtask(name: str, handler: str = "code", deps: list[str] | None = None) -> SubTask:
    return SubTask(
        id=name,
        name=name,
        description=f"Do {name}",
        handler_name=handler,
        dependencies=set(deps or []),
    )


def _make_plan(*subtasks: SubTask) -> ExecutionPlan:
    return ExecutionPlan(id="plan-1", goal="test goal", subtasks=list(subtasks))


# ---------------------------------------------------------------------------
# Agent registration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_and_list_agents():
    """Agents can be registered and listed."""
    orch = SwarmOrchestrator()
    cap = AgentCapability(handler_names={"code"}, max_concurrency=2)
    invoke = AsyncMock(return_value="ok")

    aid = orch.register_agent("coder", invoke, cap)
    assert len(orch.agents) == 1
    assert orch.agents[0].name == "coder"
    assert orch.agents[0].id == aid


@pytest.mark.asyncio
async def test_duplicate_agent_raises():
    """Registering with a duplicate id raises ValueError."""
    orch = SwarmOrchestrator()
    cap = AgentCapability(handler_names={"code"})
    invoke = AsyncMock()
    orch.register_agent("a", invoke, cap, agent_id="dup-id")

    with pytest.raises(ValueError, match="already registered"):
        orch.register_agent("b", invoke, cap, agent_id="dup-id")


# ---------------------------------------------------------------------------
# Orchestrate with pre-built plan
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_orchestrate_plan_success():
    """orchestrate_plan executes a simple single-node plan successfully."""
    orch = SwarmOrchestrator(retry_policy=RetryPolicy(max_retries=0))

    handler_result = {"output": "done"}
    invoke = AsyncMock(return_value=handler_result)
    cap = AgentCapability(handler_names={"code"})
    orch.register_agent("coder", invoke, cap)

    plan = _make_plan(_make_subtask("node-1", handler="code"))
    result = await orch.orchestrate_plan(plan)

    assert result.success
    assert result.workflow_status == WorkflowStatus.SUCCESS
    assert invoke.call_count == 1


@pytest.mark.asyncio
async def test_orchestrate_plan_with_failure():
    """When all agents fail, orchestration result is FAILED."""
    orch = SwarmOrchestrator(
        retry_policy=RetryPolicy(max_retries=0),
        fallback_policy=MagicMock(enabled=False, max_fallback_attempts=0),
    )

    invoke = AsyncMock(side_effect=RuntimeError("agent crashed"))
    cap = AgentCapability(handler_names={"code"})
    orch.register_agent("coder", invoke, cap)

    plan = _make_plan(_make_subtask("node-fail", handler="code"))
    result = await orch.orchestrate_plan(plan)

    assert not result.success
    assert result.workflow_status == WorkflowStatus.FAILED


# ---------------------------------------------------------------------------
# Distribution strategies
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_round_robin_strategy():
    """RoundRobinStrategy cycles through available agents."""
    strategy = RoundRobinStrategy()
    subtask = _make_subtask("t1", handler="code")

    invoke = AsyncMock()
    agents = [
        AgentHandle(id="a1", name="a", capability=AgentCapability(handler_names={"code"}), invoke=invoke),
        AgentHandle(id="a2", name="b", capability=AgentCapability(handler_names={"code"}), invoke=invoke),
    ]

    first = strategy.select_agent(subtask, agents)
    second = strategy.select_agent(subtask, agents)
    third = strategy.select_agent(subtask, agents)

    assert first.id == "a1"
    assert second.id == "a2"
    assert third.id == "a1"  # wraps around


@pytest.mark.asyncio
async def test_least_loaded_strategy():
    """LeastLoadedStrategy selects the agent with the lowest current_load."""
    strategy = LeastLoadedStrategy()
    subtask = _make_subtask("t1", handler="code")

    invoke = AsyncMock()
    a1 = AgentHandle(id="a1", name="a", capability=AgentCapability(handler_names={"code"}), invoke=invoke)
    a2 = AgentHandle(id="a2", name="b", capability=AgentCapability(handler_names={"code"}), invoke=invoke)
    a1.current_load = 3
    a2.current_load = 0

    selected = strategy.select_agent(subtask, [a1, a2])
    assert selected.id == "a2"


@pytest.mark.asyncio
async def test_strategy_returns_none_when_no_match():
    """Strategy returns None when no agent handles the required handler."""
    strategy = LeastLoadedStrategy()
    subtask = _make_subtask("t1", handler="nonexistent")
    invoke = AsyncMock()
    agents = [
        AgentHandle(id="a1", name="a", capability=AgentCapability(handler_names={"code"}), invoke=invoke),
    ]

    selected = strategy.select_agent(subtask, agents)
    assert selected is None


@pytest.mark.asyncio
async def test_retry_policy():
    """RetryPolicy computes correct backoff delays."""
    policy = RetryPolicy(max_retries=3, backoff_base=1.0, backoff_multiplier=2.0)

    assert policy.delay(0) == 1.0
    assert policy.delay(1) == 2.0
    assert policy.delay(2) == 4.0

    assert policy.should_retry(0, RuntimeError("x")) is True
    assert policy.should_retry(3, RuntimeError("x")) is False
