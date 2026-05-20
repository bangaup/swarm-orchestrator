"""Tests for AgentRegistry: registration, discovery, health checks."""

from __future__ import annotations

import asyncio
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.agent_state import AgentLifecycle
from src.core.agent_registry import AgentNotFoundError, AgentRegistry
from tests.conftest import DummyAgent, FailingAgent


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_register_and_get():
    """Register an agent and retrieve it by id."""
    registry = AgentRegistry()
    agent = DummyAgent(agent_id="reg-1", capabilities=["code"])

    await registry.register(agent)
    assert registry.count == 1

    fetched = await registry.get("reg-1")
    assert fetched.agent_id == "reg-1"


@pytest.mark.asyncio
async def test_get_not_found():
    """get() raises AgentNotFoundError for unknown ids."""
    registry = AgentRegistry()
    with pytest.raises(AgentNotFoundError):
        await registry.get("nonexistent")


@pytest.mark.asyncio
async def test_unregister():
    """Unregister removes the agent from the registry."""
    registry = AgentRegistry()
    agent = DummyAgent(agent_id="unreg-1")
    await registry.register(agent)
    await registry.unregister("unreg-1")
    assert registry.count == 0


@pytest.mark.asyncio
async def test_unregister_not_found():
    """Unregistering an unknown agent raises AgentNotFoundError."""
    registry = AgentRegistry()
    with pytest.raises(AgentNotFoundError):
        await registry.unregister("ghost")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_list_agents_with_type_filter():
    """list_agents filters by agent_type."""
    registry = AgentRegistry()
    a1 = DummyAgent(agent_id="d1")
    a2 = FailingAgent(agent_id="f1")

    await registry.register(a1)
    await registry.register(a2)

    dummies = await registry.list_agents(agent_type="dummy")
    assert len(dummies) == 1
    assert dummies[0].agent_id == "d1"


@pytest.mark.asyncio
async def test_find_by_capability():
    """find_by_capability returns agents with matching capabilities."""
    registry = AgentRegistry()
    a1 = DummyAgent(agent_id="c1", capabilities=["code", "review"])
    a2 = DummyAgent(agent_id="c2", capabilities=["review"])

    # Set lifecycle to READY so they're discoverable
    await a1.startup()
    a1._state.lifecycle = AgentLifecycle.READY
    await a2.startup()
    a2._state.lifecycle = AgentLifecycle.READY

    await registry.register(a1)
    await registry.register(a2)

    coders = await registry.find_by_capability("code")
    assert len(coders) == 1
    assert coders[0].agent_id == "c1"

    reviewers = await registry.find_by_capability("review")
    assert len(reviewers) == 2


@pytest.mark.asyncio
async def test_find_best_match():
    """find_best_match returns the agent covering the most required capabilities."""
    registry = AgentRegistry()
    a1 = DummyAgent(agent_id="m1", capabilities=["code"])
    a2 = DummyAgent(agent_id="m2", capabilities=["code", "review"])

    await a1.startup()
    a1._state.lifecycle = AgentLifecycle.READY
    await a2.startup()
    a2._state.lifecycle = AgentLifecycle.READY

    await registry.register(a1)
    await registry.register(a2)

    best = await registry.find_best_match(["code", "review"])
    assert best is not None
    assert best.agent_id == "m2"


# ---------------------------------------------------------------------------
# Health checks
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_health_check_healthy_agent():
    """A healthy agent passes the health check."""
    registry = AgentRegistry()
    agent = DummyAgent(agent_id="h1")
    await agent.startup()
    agent._state.lifecycle = AgentLifecycle.RUNNING
    await registry.register(agent)

    healthy = await registry.check_health("h1")
    assert healthy is True


@pytest.mark.asyncio
async def test_health_check_eviction():
    """An agent exceeding the unhealthy threshold is evicted."""
    registry = AgentRegistry(unhealthy_threshold=2)

    agent = DummyAgent(agent_id="evict-1")
    # Set to ERROR so default health check returns False
    agent._state.lifecycle = AgentLifecycle.ERROR
    await registry.register(agent)

    # First failure
    healthy1 = await registry.check_health("evict-1")
    assert healthy1 is False
    assert registry.count == 1  # still registered

    # Second failure → eviction
    healthy2 = await registry.check_health("evict-1")
    assert healthy2 is False
    assert registry.count == 0  # evicted


@pytest.mark.asyncio
async def test_event_hooks():
    """Lifecycle hooks fire on register/unregister."""
    registry = AgentRegistry()
    events: list[tuple[str, str]] = []

    async def hook(agent_id: str, event: str, state) -> None:
        events.append((agent_id, event))

    registry.add_hook(hook)

    agent = DummyAgent(agent_id="hook-1")
    await registry.register(agent)
    await registry.unregister("hook-1")

    assert ("hook-1", "registered") in events
    assert ("hook-1", "unregistered") in events
