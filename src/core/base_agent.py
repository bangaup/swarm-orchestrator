"""
SwarmAgent — Base Agent

Abstract base class that every concrete agent must subclass.  Provides the
lifecycle scaffold (initialise → ready → running → stopped) together with the
four core extension points: ``plan``, ``execute``, ``reflect``, ``communicate``.

Subclasses implement the abstract methods; the base class handles metrics,
heartbeat, graceful shutdown, and error bookkeeping.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any

from .agent_state import (
    AgentLifecycle,
    AgentMessage,
    AgentMetrics,
    AgentState,
    TaskDefinition,
    TaskResult,
    TaskStatus,
)

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """
    Abstract base class for all SwarmAgent agents.

    Lifecycle
    ---------
    1. ``__init__`` — creates state, does **not** start work.
    2. ``startup()`` — async initialisation hook; transitions to *ready*.
    3. ``run()`` — main loop; transitions to *running*.
    4. ``shutdown()`` — graceful stop; transitions to *stopped*.

    Subclass contract
    -----------------
    * Implement ``plan()``, ``execute()``, ``reflect()``, ``communicate()``.
    * Optionally override ``startup()`` / ``shutdown()`` for resource init/teardown.
    """

    def __init__(
        self,
        agent_type: str = "base",
        agent_id: str | None = None,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        heartbeat_interval_s: float = 10.0,
    ) -> None:
        self._state = AgentState(
            agent_id=agent_id or str(uuid.uuid4()),
            agent_type=agent_type,
            capabilities=capabilities or [],
            metadata=metadata or {},
        )
        self._heartbeat_interval_s = heartbeat_interval_s
        self._heartbeat_task: asyncio.Task | None = None
        self._shutdown_event = asyncio.Event()
        self._logger = logging.getLogger(f"{__name__}.{self._state.agent_id[:8]}")

    # -- Properties ---------------------------------------------------------

    @property
    def agent_id(self) -> str:
        return self._state.agent_id

    @property
    def agent_type(self) -> str:
        return self._state.agent_type

    @property
    def state(self) -> AgentState:
        return self._state

    @property
    def metrics(self) -> AgentMetrics:
        return self._state.metrics

    @property
    def lifecycle(self) -> AgentLifecycle:
        return self._state.lifecycle

    @property
    def capabilities(self) -> list[str]:
        return self._state.capabilities

    # -- Lifecycle ----------------------------------------------------------

    async def startup(self) -> None:
        """Async initialisation hook. Override to allocate resources."""
        self._logger.info("Agent %s starting up", self.agent_id)
        self._state.lifecycle = AgentLifecycle.INITIALIZING
        self._state.touch()

    async def run(self) -> None:
        """Start the heartbeat and enter the main event loop."""
        await self.startup()
        self._state.lifecycle = AgentLifecycle.READY
        self._state.touch()

        self._heartbeat_task = asyncio.create_task(self._heartbeat_loop())
        self._state.lifecycle = AgentLifecycle.RUNNING
        self._logger.info("Agent %s is now RUNNING", self.agent_id)

        try:
            await self._shutdown_event.wait()
        finally:
            await self._teardown()

    async def shutdown(self) -> None:
        """Signal the agent to stop gracefully."""
        self._logger.info("Agent %s shutting down", self.agent_id)
        self._state.lifecycle = AgentLifecycle.STOPPING
        self._state.touch()
        self._shutdown_event.set()

    async def _teardown(self) -> None:
        """Internal teardown — cancel heartbeat, call user hook."""
        if self._heartbeat_task and not self._heartbeat_task.done():
            self._heartbeat_task.cancel()
            try:
                await self._heartbeat_task
            except asyncio.CancelledError:
                pass
        await self._on_shutdown()
        self._state.lifecycle = AgentLifecycle.STOPPED
        self._state.touch()
        self._logger.info("Agent %s stopped", self.agent_id)

    async def _on_shutdown(self) -> None:
        """Override for custom cleanup."""
        pass

    # -- Heartbeat ----------------------------------------------------------

    async def _heartbeat_loop(self) -> None:
        """Background coroutine that periodically updates the heartbeat."""
        while not self._shutdown_event.is_set():
            self._state.metrics.heartbeat()
            self._state.touch()
            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=self._heartbeat_interval_s,
                )
                break  # shutdown was signalled
            except asyncio.TimeoutError:
                pass  # normal — just tick again

    # -- Core abstract methods ----------------------------------------------

    @abstractmethod
    async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]:
        """
        Produce an execution plan for *task*.

        Returns a list of plan-steps, each step being a dict with at least a
        ``"type"`` key.  The default ``execute`` implementation passes these
        steps through one at a time, but agents may override the flow.
        """
        ...

    @abstractmethod
    async def execute(self, task: TaskDefinition) -> TaskResult:
        """
        Execute a task and return a ``TaskResult``.

        The base-class helper ``_execute_with_metrics`` wraps this with
        timing and error handling; concrete agents should call it (or
        replicate the pattern).
        """
        ...

    @abstractmethod
    async def reflect(self, result: TaskResult) -> dict[str, Any]:
        """
        Inspect the result of an execution and produce reflection insights.

        Used for self-improvement loops — e.g. updating a strategy, logging
        lessons learned, or triggering re-planning.
        """
        ...

    @abstractmethod
    async def communicate(self, message: AgentMessage) -> AgentMessage | None:
        """
        Handle an inbound message and optionally return a reply.

        Agents may also *send* proactive messages by publishing to the
        message bus (injected via the concrete subclass).
        """
        ...

    # -- Helpers ------------------------------------------------------------

    async def execute_with_metrics(self, task: TaskDefinition) -> TaskResult:
        """
        Wrapper around ``execute`` that tracks timing, retries, and metrics.

        Concrete agents are encouraged to delegate here.
        """
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(timezone.utc)
        self._state.current_task_id = task.task_id
        self._state.touch()
        start = time.monotonic()

        try:
            result = await self.execute(task)
            elapsed = time.monotonic() - start
            result.execution_time_s = elapsed
            self._state.metrics.record_success(elapsed)
            task.status = TaskStatus.COMPLETED
            task.completed_at = datetime.now(timezone.utc)
            task.result = result.output
            self._logger.info(
                "Task %s completed in %.2fs", task.task_id, elapsed,
            )
            return result
        except asyncio.CancelledError:
            task.status = TaskStatus.CANCELLED
            raise
        except Exception as exc:
            elapsed = time.monotonic() - start
            error_msg = f"{type(exc).__name__}: {exc}"
            self._state.metrics.record_failure(error_msg)
            task.status = TaskStatus.FAILED
            task.error = error_msg
            self._state.lifecycle = AgentLifecycle.ERROR
            self._logger.exception("Task %s failed", task.task_id)
            return TaskResult(
                task_id=task.task_id,
                agent_id=self.agent_id,
                success=False,
                error=error_msg,
                execution_time_s=elapsed,
            )
        finally:
            self._state.current_task_id = None
            self._state.touch()

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-safe snapshot of the agent's full state."""
        return self._state.model_dump(mode="json")
