"""
SwarmAgent — Agent Registry

Central directory for agent discovery, health-check management, and
capability-based matching.  The registry is the single source of truth for
*which agents exist* and *what they can do*.

Thread-safe for concurrent asyncio access via an internal lock.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, Type

from .base_agent import BaseAgent
from .agent_state import AgentLifecycle, AgentState

logger = logging.getLogger(__name__)

# Type alias for health-check callbacks
HealthCheckFn = Callable[[BaseAgent], Coroutine[Any, Any, bool]]


class AgentNotFoundError(KeyError):
    """Raised when an agent id is not found in the registry."""


class AgentRegistry:
    """
    In-process registry for managing agent instances.

    Features
    --------
    * Register / unregister agents by id.
    * Discover agents by capability string.
    * Periodic health checks with automatic unhealthy-agent eviction.
    * Event hooks for agent lifecycle changes.
    """

    def __init__(
        self,
        health_check_interval_s: float = 30.0,
        unhealthy_threshold: int = 3,
        default_health_check: HealthCheckFn | None = None,
    ) -> None:
        self._agents: dict[str, BaseAgent] = {}
        self._health_failures: dict[str, int] = {}
        self._health_check_interval_s = health_check_interval_s
        self._unhealthy_threshold = unhealthy_threshold
        self._default_health_check = default_health_check or self._default_health
        self._lock = asyncio.Lock()
        self._health_task: asyncio.Task | None = None
        self._running = False

        # Event hooks: list of async callbacks(agent_id, event_name, state)
        self._hooks: list[
            Callable[[str, str, AgentState | None], Coroutine[Any, Any, None]]
        ] = []

    # -- Lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        """Start the background health-check loop."""
        if self._running:
            return
        self._running = True
        self._health_task = asyncio.create_task(self._health_loop())
        logger.info("AgentRegistry started (health every %.0fs)", self._health_check_interval_s)

    async def stop(self) -> None:
        """Stop the health-check loop."""
        self._running = False
        if self._health_task and not self._health_task.done():
            self._health_task.cancel()
            try:
                await self._health_task
            except asyncio.CancelledError:
                pass
        logger.info("AgentRegistry stopped")

    # -- Registration -------------------------------------------------------

    async def register(self, agent: BaseAgent) -> None:
        """Register an agent.  Overwrites any previous entry with the same id."""
        async with self._lock:
            self._agents[agent.agent_id] = agent
            self._health_failures[agent.agent_id] = 0
        await self._fire_hook(agent.agent_id, "registered", agent.state)
        logger.info("Registered agent %s (%s)", agent.agent_id, agent.agent_type)

    async def unregister(self, agent_id: str) -> None:
        """Remove an agent from the registry."""
        async with self._lock:
            agent = self._agents.pop(agent_id, None)
            self._health_failures.pop(agent_id, None)
        if agent is None:
            raise AgentNotFoundError(agent_id)
        await self._fire_hook(agent_id, "unregistered", None)
        logger.info("Unregistered agent %s", agent_id)

    # -- Discovery ----------------------------------------------------------

    async def get(self, agent_id: str) -> BaseAgent:
        """Return an agent by id, or raise ``AgentNotFoundError``."""
        async with self._lock:
            try:
                return self._agents[agent_id]
            except KeyError:
                raise AgentNotFoundError(agent_id)

    async def list_agents(
        self,
        *,
        agent_type: str | None = None,
        lifecycle: AgentLifecycle | None = None,
    ) -> list[BaseAgent]:
        """List registered agents with optional filters."""
        async with self._lock:
            agents = list(self._agents.values())
        if agent_type:
            agents = [a for a in agents if a.agent_type == agent_type]
        if lifecycle:
            agents = [a for a in agents if a.lifecycle == lifecycle]
        return agents

    async def find_by_capability(self, capability: str) -> list[BaseAgent]:
        """Return all agents whose capability list includes *capability*."""
        async with self._lock:
            return [
                a for a in self._agents.values()
                if capability in a.capabilities
                and a.lifecycle in {AgentLifecycle.READY, AgentLifecycle.RUNNING}
            ]

    async def find_best_match(
        self,
        required_capabilities: list[str],
        *,
        prefer_type: str | None = None,
    ) -> BaseAgent | None:
        """
        Return the agent that covers the most *required_capabilities*.

        Ties are broken by matching ``prefer_type``, then by lowest task
        load (fewest running tasks).  Returns ``None`` if no agent covers
        at least one required capability.
        """
        candidates: list[tuple[int, bool, BaseAgent]] = []
        async with self._lock:
            for agent in self._agents.values():
                if agent.lifecycle not in {AgentLifecycle.READY, AgentLifecycle.RUNNING}:
                    continue
                matched = sum(1 for c in required_capabilities if c in agent.capabilities)
                if matched == 0:
                    continue
                type_match = prefer_type is not None and agent.agent_type == prefer_type
                candidates.append((matched, type_match, agent))

        if not candidates:
            return None

        # Sort: most capabilities first, then type match, then by least busy
        candidates.sort(key=lambda t: (-t[0], not t[1], t[2].state.current_task_id is not None))
        return candidates[0][2]

    # -- Health Checks ------------------------------------------------------

    async def check_health(self, agent_id: str) -> bool:
        """Run a health check on a single agent.  Returns ``True`` if healthy."""
        agent = await self.get(agent_id)
        try:
            healthy = await self._default_health_check(agent)
        except Exception:
            healthy = False

        async with self._lock:
            if healthy:
                self._health_failures[agent_id] = 0
            else:
                self._health_failures[agent_id] = (
                    self._health_failures.get(agent_id, 0) + 1
                )
                if self._health_failures[agent_id] >= self._unhealthy_threshold:
                    logger.warning(
                        "Agent %s exceeded unhealthy threshold (%d), evicting",
                        agent_id,
                        self._unhealthy_threshold,
                    )
                    self._agents.pop(agent_id, None)
                    self._health_failures.pop(agent_id, None)
                    await self._fire_hook(agent_id, "evicted", None)

        return healthy

    async def _health_loop(self) -> None:
        """Background loop that checks all registered agents."""
        while self._running:
            await asyncio.sleep(self._health_check_interval_s)
            async with self._lock:
                agent_ids = list(self._agents.keys())
            for aid in agent_ids:
                try:
                    await self.check_health(aid)
                except AgentNotFoundError:
                    pass  # removed between list and check
                except Exception:
                    logger.exception("Health check error for agent %s", aid)

    @staticmethod
    async def _default_health(agent: BaseAgent) -> bool:
        """Default health check: agent must be in a non-error lifecycle."""
        return agent.lifecycle not in {AgentLifecycle.ERROR, AgentLifecycle.STOPPED}

    # -- Event hooks --------------------------------------------------------

    def add_hook(
        self,
        hook: Callable[[str, str, AgentState | None], Coroutine[Any, Any, None]],
    ) -> None:
        """Register an async hook for lifecycle events."""
        self._hooks.append(hook)

    async def _fire_hook(self, agent_id: str, event: str, state: AgentState | None) -> None:
        for hook in self._hooks:
            try:
                await hook(agent_id, event, state)
            except Exception:
                logger.exception("Hook error for %s on %s", agent_id, event)

    # -- Introspection ------------------------------------------------------

    @property
    def count(self) -> int:
        return len(self._agents)

    def snapshot(self) -> list[dict[str, Any]]:
        """Return JSON-safe snapshot of every registered agent's state."""
        return [a.snapshot() for a in self._agents.values()]
