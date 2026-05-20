"""
SwarmOrchestrator — main entry point for the multi-agent orchestration layer.

Responsibilities:
  • Manage a pool of heterogeneous agents
  • Decompose complex goals into subtasks via PlannerAgent
  • Distribute subtasks across the agent pool
  • Collect and merge results
  • Handle failures with configurable retry / fallback policies

Design Patterns:
  - Strategy : pluggable TaskDistributionStrategy
  - Observer : OrchestratorObserver for lifecycle hooks
"""

from __future__ import annotations

import asyncio
import enum
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    Sequence,
)

from .planner_agent import (
    ExecutionPlan,
    PlannerAgent,
    PlanningError,
    PlanningStrategy,
    SubTask,
    TaskPriority,
)
from .workflow_engine import (
    CheckpointStore,
    LoggingObserver,
    NodeResult,
    ParallelStrategy,
    SequentialStrategy,
    WorkflowBuilder,
    WorkflowDeadlockError,
    WorkflowInstance,
    WorkflowObserver,
    WorkflowStatus,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

class AgentStatus(enum.Enum):
    IDLE = "idle"
    BUSY = "busy"
    OFFLINE = "offline"
    ERROR = "error"


@dataclass
class AgentCapability:
    """Describes what a particular agent can do."""
    handler_names: Set[str]
    max_concurrency: int = 1
    tags: Set[str] = field(default_factory=set)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentHandle:
    """Lightweight reference to a registered agent."""
    id: str
    name: str
    capability: AgentCapability
    invoke: Callable[..., Awaitable[Any]]
    status: AgentStatus = AgentStatus.IDLE
    current_load: int = 0
    total_tasks_run: int = 0
    total_failures: int = 0

    @property
    def available(self) -> bool:
        return (
            self.status == AgentStatus.IDLE
            and self.current_load < self.capability.max_concurrency
        )


@dataclass
class OrchestrationResult:
    """Aggregated outcome of a full orchestration run."""
    orchestration_id: str
    goal: str
    plan: ExecutionPlan
    workflow_status: WorkflowStatus
    node_results: Dict[str, NodeResult]
    started_at: datetime
    finished_at: Optional[datetime] = None
    error: Optional[BaseException] = None

    @property
    def elapsed(self) -> Optional[float]:
        if self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None

    @property
    def success(self) -> bool:
        return self.workflow_status == WorkflowStatus.SUCCESS


# ---------------------------------------------------------------------------
# Task distribution strategies
# ---------------------------------------------------------------------------

class TaskDistributionStrategy(ABC):
    """Decides which agent handles each subtask."""

    @abstractmethod
    def select_agent(
        self,
        subtask: SubTask,
        agents: List[AgentHandle],
    ) -> Optional[AgentHandle]:
        """Return the best agent for *subtask*, or None if nobody is available."""
        ...


class RoundRobinStrategy(TaskDistributionStrategy):
    """Simple round-robin across available agents."""

    def __init__(self) -> None:
        self._index = 0

    def select_agent(
        self,
        subtask: SubTask,
        agents: List[AgentHandle],
    ) -> Optional[AgentHandle]:
        candidates = [
            a for a in agents
            if a.available and subtask.handler_name in a.capability.handler_names
        ]
        if not candidates:
            return None
        agent = candidates[self._index % len(candidates)]
        self._index += 1
        return agent


class LeastLoadedStrategy(TaskDistributionStrategy):
    """Prefer the agent with the lowest current load."""

    def select_agent(
        self,
        subtask: SubTask,
        agents: List[AgentHandle],
    ) -> Optional[AgentHandle]:
        candidates = [
            a for a in agents
            if a.available and subtask.handler_name in a.capability.handler_names
        ]
        if not candidates:
            return None
        return min(candidates, key=lambda a: a.current_load)


class PriorityAffinityStrategy(TaskDistributionStrategy):
    """
    Prefer agents tagged with the subtask's priority; fall back to
    least-loaded among the rest.
    """

    def select_agent(
        self,
        subtask: SubTask,
        agents: List[AgentHandle],
    ) -> Optional[AgentHandle]:
        candidates = [
            a for a in agents
            if a.available and subtask.handler_name in a.capability.handler_names
        ]
        if not candidates:
            return None
        # try tag match
        tag = subtask.priority.name.lower()
        tagged = [a for a in candidates if tag in a.capability.tags]
        if tagged:
            return min(tagged, key=lambda a: a.current_load)
        return min(candidates, key=lambda a: a.current_load)


# ---------------------------------------------------------------------------
# Orchestrator observer
# ---------------------------------------------------------------------------

class OrchestratorObserver(ABC):
    """Hooks into orchestrator lifecycle."""

    async def on_orchestration_start(self, orch_id: str, goal: str) -> None: ...

    async def on_plan_created(self, orch_id: str, plan: ExecutionPlan) -> None: ...

    async def on_subtask_assigned(self, orch_id: str, subtask: SubTask, agent_id: str) -> None: ...

    async def on_subtask_complete(self, orch_id: str, subtask: SubTask, result: Any) -> None: ...

    async def on_subtask_failed(self, orch_id: str, subtask: SubTask, error: BaseException) -> None: ...

    async def on_orchestration_end(self, orch_id: str, result: OrchestrationResult) -> None: ...


class DefaultOrchestratorObserver(OrchestratorObserver):
    """Logs all events."""

    async def on_orchestration_start(self, orch_id: str, goal: str) -> None:
        logger.info("Orchestration %s started: %s", orch_id, goal)

    async def on_plan_created(self, orch_id: str, plan: ExecutionPlan) -> None:
        logger.info("Orchestration %s plan created with %d subtasks", orch_id, len(plan.subtasks))

    async def on_subtask_assigned(self, orch_id: str, subtask: SubTask, agent_id: str) -> None:
        logger.debug("Orch %s: assigned '%s' -> agent %s", orch_id, subtask.name, agent_id)

    async def on_subtask_complete(self, orch_id: str, subtask: SubTask, result: Any) -> None:
        logger.info("Orch %s: subtask '%s' completed", orch_id, subtask.name)

    async def on_subtask_failed(self, orch_id: str, subtask: SubTask, error: BaseException) -> None:
        logger.warning("Orch %s: subtask '%s' failed: %s", orch_id, subtask.name, error)

    async def on_orchestration_end(self, orch_id: str, result: OrchestrationResult) -> None:
        logger.info(
            "Orchestration %s finished: status=%s elapsed=%.2fs",
            orch_id, result.workflow_status.value, result.elapsed or 0,
        )


# ---------------------------------------------------------------------------
# Retry / Fallback policies
# ---------------------------------------------------------------------------

@dataclass
class RetryPolicy:
    max_retries: int = 2
    backoff_base: float = 1.0
    backoff_multiplier: float = 2.0
    retryable_exceptions: tuple = (Exception,)

    def delay(self, attempt: int) -> float:
        return self.backoff_base * (self.backoff_multiplier ** attempt)

    def should_retry(self, attempt: int, error: BaseException) -> bool:
        return attempt < self.max_retries and isinstance(error, self.retryable_exceptions)


@dataclass
class FallbackPolicy:
    """If the selected agent fails, try the next-best agent."""
    enabled: bool = True
    max_fallback_attempts: int = 2


# ---------------------------------------------------------------------------
# SwarmOrchestrator
# ---------------------------------------------------------------------------

class SwarmOrchestrator:
    """
    Main orchestration engine.

    Usage:
        orchestrator = SwarmOrchestrator()
        orchestrator.register_agent("coder", coder_invoke, capability)
        result = await orchestrator.orchestrate("Build a REST API for user management")
    """

    def __init__(
        self,
        planner: Optional[PlannerAgent] = None,
        distribution_strategy: Optional[TaskDistributionStrategy] = None,
        retry_policy: Optional[RetryPolicy] = None,
        fallback_policy: Optional[FallbackPolicy] = None,
        observer: Optional[OrchestratorObserver] = None,
        checkpoint_store: Optional[CheckpointStore] = None,
        max_concurrency: int = 0,
    ):
        self._planner = planner or PlannerAgent()
        self._distribution = distribution_strategy or LeastLoadedStrategy()
        self._retry = retry_policy or RetryPolicy()
        self._fallback = fallback_policy or FallbackPolicy()
        self._observer = observer or DefaultOrchestratorObserver()
        self._checkpoint_store = checkpoint_store
        self._max_concurrency = max_concurrency
        self._agents: Dict[str, AgentHandle] = {}

    # -- agent management ----------------------------------------------------

    def register_agent(
        self,
        name: str,
        invoke: Callable[..., Awaitable[Any]],
        capability: AgentCapability,
        agent_id: Optional[str] = None,
    ) -> str:
        """Register an agent and return its id."""
        aid = agent_id or str(uuid.uuid4())
        if aid in self._agents:
            raise ValueError(f"Agent already registered: {aid}")
        self._agents[aid] = AgentHandle(
            id=aid,
            name=name,
            capability=capability,
            invoke=invoke,
        )
        logger.info("Registered agent '%s' (%s) — handlers: %s", name, aid, capability.handler_names)
        return aid

    def unregister_agent(self, agent_id: str) -> None:
        self._agents.pop(agent_id, None)

    def get_agent(self, agent_id: str) -> AgentHandle:
        return self._agents[agent_id]

    @property
    def agents(self) -> List[AgentHandle]:
        return list(self._agents.values())

    @property
    def available_agents(self) -> List[AgentHandle]:
        return [a for a in self._agents.values() if a.available]

    # -- orchestration -------------------------------------------------------

    async def orchestrate(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
    ) -> OrchestrationResult:
        """
        High-level entry point: plan → distribute → execute → collect.
        """
        orch_id = str(uuid.uuid4())
        started = datetime.now(timezone.utc)
        await self._observer.on_orchestration_start(orch_id, goal)

        result = OrchestrationResult(
            orchestration_id=orch_id,
            goal=goal,
            plan=ExecutionPlan(id="", goal="", subtasks=[]),
            workflow_status=WorkflowStatus.CREATED,
            node_results={},
            started_at=started,
        )

        try:
            # 1. Plan
            available_handlers = self._collect_handler_names()
            plan = await self._planner.create_plan(
                goal=goal,
                context=context or {},
                available_handlers=available_handlers,
            )
            result.plan = plan
            await self._observer.on_plan_created(orch_id, plan)

            # 2. Build workflow with agent-backed handlers
            workflow = self._build_workflow(orch_id, plan)

            # 3. Execute
            node_results = await workflow.run()
            result.node_results = node_results
            result.workflow_status = workflow.status

        except (PlanningError, WorkflowDeadlockError) as exc:
            result.workflow_status = WorkflowStatus.FAILED
            result.error = exc
            logger.error("Orchestration %s failed: %s", orch_id, exc)
        except Exception as exc:
            result.workflow_status = WorkflowStatus.FAILED
            result.error = exc
            logger.exception("Orchestration %s encountered unexpected error", orch_id)
        finally:
            result.finished_at = datetime.now(timezone.utc)
            await self._observer.on_orchestration_end(orch_id, result)

        return result

    async def orchestrate_plan(
        self,
        plan: ExecutionPlan,
    ) -> OrchestrationResult:
        """Execute a pre-built plan directly (skips planning phase)."""
        orch_id = str(uuid.uuid4())
        started = datetime.now(timezone.utc)
        await self._observer.on_orchestration_start(orch_id, plan.goal)
        await self._observer.on_plan_created(orch_id, plan)

        result = OrchestrationResult(
            orchestration_id=orch_id,
            goal=plan.goal,
            plan=plan,
            workflow_status=WorkflowStatus.CREATED,
            node_results={},
            started_at=started,
        )

        try:
            workflow = self._build_workflow(orch_id, plan)
            node_results = await workflow.run()
            result.node_results = node_results
            result.workflow_status = workflow.status
        except Exception as exc:
            result.workflow_status = WorkflowStatus.FAILED
            result.error = exc
            logger.exception("Orchestration %s failed", orch_id)
        finally:
            result.finished_at = datetime.now(timezone.utc)
            await self._observer.on_orchestration_end(orch_id, result)

        return result

    # -- internal ------------------------------------------------------------

    def _collect_handler_names(self) -> Set[str]:
        names: Set[str] = set()
        for agent in self._agents.values():
            names |= agent.capability.handler_names
        return names

    def _build_workflow(self, orch_id: str, plan: ExecutionPlan) -> WorkflowInstance:
        builder = WorkflowBuilder(workflow_id=orch_id)
        builder.with_strategy(
            ParallelStrategy(max_concurrency=self._max_concurrency)
        )
        if self._checkpoint_store:
            builder.with_checkpoints(self._checkpoint_store)

        for task in plan.subtasks:
            handler = self._make_distributed_handler(task)
            builder.add_node(
                node_id=task.id,
                name=task.name,
                handler=handler,
                dependencies=set(task.dependencies),
                max_retries=self._retry.max_retries,
                retry_delay=self._retry.backoff_base,
                timeout=task.timeout,
                metadata=task.metadata,
            )

        return builder.build()

    def _make_distributed_handler(
        self,
        subtask: SubTask,
    ) -> Callable[..., Awaitable[Any]]:
        """
        Wrap a subtask so that it is dispatched to the best available agent
        at execution time, with retry + fallback.
        """
        orch_id_ref = self  # capture for closure
        retry = self._retry
        fallback = self._fallback
        distribution = self._distribution
        observer = self._observer
        agents_dict = self._agents

        async def _handler(**kwargs: Any) -> Any:
            # select primary agent
            agents = list(agents_dict.values())
            primary = distribution.select_agent(subtask, agents)
            if primary is None:
                raise OrchestrationError(
                    f"No agent available for handler '{subtask.handler_name}'"
                )

            # try primary (+ retries)
            last_error: Optional[BaseException] = None
            for attempt in range(retry.max_retries + 1):
                try:
                    primary.current_load += 1
                    primary.status = AgentStatus.BUSY
                    await observer.on_subtask_assigned(
                        "", subtask, primary.id
                    )
                    output = await primary.invoke(subtask, **kwargs)
                    primary.total_tasks_run += 1
                    primary.current_load = max(0, primary.current_load - 1)
                    if primary.current_load == 0:
                        primary.status = AgentStatus.IDLE
                    await observer.on_subtask_complete("", subtask, output)
                    return output
                except Exception as exc:
                    primary.current_load = max(0, primary.current_load - 1)
                    if primary.current_load == 0:
                        primary.status = AgentStatus.IDLE
                    primary.total_failures += 1
                    last_error = exc
                    await observer.on_subtask_failed("", subtask, exc)
                    if retry.should_retry(attempt, exc):
                        delay = retry.delay(attempt)
                        logger.warning(
                            "Subtask '%s' attempt %d failed, retrying in %.1fs: %s",
                            subtask.name, attempt + 1, delay, exc,
                        )
                        await asyncio.sleep(delay)
                    else:
                        break

            # fallback to another agent
            if fallback.enabled:
                candidates = [
                    a for a in agents
                    if a.available
                    and a.id != primary.id
                    and subtask.handler_name in a.capability.handler_names
                ]
                for fb_agent in candidates[: fallback.max_fallback_attempts]:
                    try:
                        fb_agent.current_load += 1
                        fb_agent.status = AgentStatus.BUSY
                        await observer.on_subtask_assigned("", subtask, fb_agent.id)
                        output = await fb_agent.invoke(subtask, **kwargs)
                        fb_agent.total_tasks_run += 1
                        fb_agent.current_load = max(0, fb_agent.current_load - 1)
                        if fb_agent.current_load == 0:
                            fb_agent.status = AgentStatus.IDLE
                        await observer.on_subtask_complete("", subtask, output)
                        return output
                    except Exception as exc:
                        fb_agent.current_load = max(0, fb_agent.current_load - 1)
                        if fb_agent.current_load == 0:
                            fb_agent.status = AgentStatus.IDLE
                        fb_agent.total_failures += 1
                        last_error = exc
                        logger.warning("Fallback agent %s also failed: %s", fb_agent.id, exc)

            raise OrchestrationError(
                f"Subtask '{subtask.name}' failed after retries and fallbacks"
            ) from last_error

        return _handler


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class OrchestrationError(RuntimeError):
    """Raised when the orchestrator cannot complete a goal."""
