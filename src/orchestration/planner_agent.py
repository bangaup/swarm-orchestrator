"""
PlannerAgent — analyses high-level goals, decomposes them into subtasks,
produces execution DAGs, optimises ordering, and estimates resources.

Design Patterns:
  - Strategy : pluggable PlanningStrategy implementations
  - Builder  : PlanBuilder for fluent plan construction
"""

from __future__ import annotations

import asyncio
import enum
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from .workflow_engine import WorkflowBuilder, WorkflowInstance

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

class TaskPriority(enum.IntEnum):
    CRITICAL = 0
    HIGH = 1
    MEDIUM = 2
    LOW = 3


class ResourceKind(enum.Enum):
    CPU = "cpu"
    MEMORY = "memory"
    GPU = "gpu"
    NETWORK = "network"
    EXTERNAL_API = "external_api"


@dataclass
class ResourceEstimate:
    """Estimated resources for a single subtask."""
    kind: ResourceKind
    amount: float
    unit: str = ""
    notes: str = ""


@dataclass
class SubTask:
    """Atomic unit produced by the planner."""
    id: str
    name: str
    description: str
    handler_name: str
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)
    dependencies: Set[str] = field(default_factory=set)
    priority: TaskPriority = TaskPriority.MEDIUM
    max_retries: int = 1
    timeout: Optional[float] = None
    resources: List[ResourceEstimate] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionPlan:
    """Complete plan produced by the planner — convertible to a WorkflowInstance."""
    id: str
    goal: str
    subtasks: List[SubTask]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    estimated_duration: Optional[float] = None
    total_resources: Dict[ResourceKind, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # convenience ----------------------------------------------------------------

    @property
    def task_map(self) -> Dict[str, SubTask]:
        return {t.id: t for t in self.subtasks}

    def topological_order(self) -> List[SubTask]:
        """Return subtasks in a valid topological execution order."""
        task_map = self.task_map
        in_degree: Dict[str, int] = {t.id: 0 for t in self.subtasks}
        children: Dict[str, List[str]] = {t.id: [] for t in self.subtasks}
        for t in self.subtasks:
            for dep in t.dependencies:
                children[dep].append(t.id)
                in_degree[t.id] += 1
        queue = [tid for tid, deg in in_degree.items() if deg == 0]
        order: List[SubTask] = []
        while queue:
            # stable sort by priority inside same level
            queue.sort(key=lambda tid: task_map[tid].priority)
            tid = queue.pop(0)
            order.append(task_map[tid])
            for child in children[tid]:
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
        if len(order) != len(self.subtasks):
            raise ValueError("Cycle detected in execution plan")
        return order

    def critical_path(self) -> List[str]:
        """Estimate the critical path (longest dependency chain by timeout)."""
        task_map = self.task_map
        topo = self.topological_order()
        dist: Dict[str, float] = {t.id: 0.0 for t in self.subtasks}
        prev: Dict[str, Optional[str]] = {t.id: None for t in self.subtasks}
        for t in topo:
            w = t.timeout or 30.0  # default weight
            for dep in t.dependencies:
                if dist[dep] + w > dist[t.id]:
                    dist[t.id] = dist[dep] + w
                    prev[t.id] = dep
        # walk back from max
        end = max(dist, key=lambda k: dist[k])
        path: List[str] = [end]
        while prev[end] is not None:
            end = prev[end]
            path.append(end)
        path.reverse()
        return path


# ---------------------------------------------------------------------------
# Planning strategy interface
# ---------------------------------------------------------------------------

class PlanningStrategy(ABC):
    """Strategy pattern — each implementation uses a different decomposition approach."""

    @abstractmethod
    async def decompose(
        self,
        goal: str,
        context: Dict[str, Any],
        available_handlers: Set[str],
    ) -> List[SubTask]:
        """Return an ordered list of SubTasks (edges encoded via dependencies)."""
        ...


class RuleBasedPlanningStrategy(PlanningStrategy):
    """Heuristic planner that applies hand-crafted rules to split goals."""

    def __init__(self, rules: Optional[List[Callable]] = None):
        self._rules = rules or []

    async def decompose(
        self,
        goal: str,
        context: Dict[str, Any],
        available_handlers: Set[str],
    ) -> List[SubTask]:
        tasks: List[SubTask] = []
        tokens = goal.lower().split()

        # -- generic decomposition heuristic ----------------------------------
        # 1. always start with an analysis step
        tasks.append(SubTask(
            id=str(uuid.uuid4()),
            name="analyse_goal",
            description=f"Analyse the goal: {goal}",
            handler_name="analyse_goal",
            priority=TaskPriority.CRITICAL,
        ))

        # 2. if the goal mentions data, add a data-prep step
        data_keywords = {"data", "dataset", "csv", "json", "database", "fetch", "load"}
        if data_keywords & set(tokens):
            prep_id = str(uuid.uuid4())
            tasks.append(SubTask(
                id=prep_id,
                name="prepare_data",
                description="Prepare / load required data",
                handler_name="prepare_data",
                dependencies={tasks[0].id},
                resources=[ResourceEstimate(ResourceKind.MEMORY, 512, "MB")],
            ))

        # 3. core processing step
        process_id = str(uuid.uuid4())
        deps = {tasks[-1].id} if len(tasks) > 1 else {tasks[0].id}
        tasks.append(SubTask(
            id=process_id,
            name="process",
            description=f"Execute core processing for: {goal}",
            handler_name="process_task",
            dependencies=deps,
            resources=[ResourceEstimate(ResourceKind.CPU, 1.0, "core")],
        ))

        # 4. validation / review step
        tasks.append(SubTask(
            id=str(uuid.uuid4()),
            name="validate_result",
            description="Validate and summarise results",
            handler_name="validate_result",
            dependencies={process_id},
            priority=TaskPriority.HIGH,
        ))

        # apply any custom rules
        for rule in self._rules:
            extra = rule(goal, context)
            if extra:
                tasks.extend(extra)

        return tasks


class LLMPlanningStrategy(PlanningStrategy):
    """Planner that delegates decomposition to an LLM (stubbed here)."""

    def __init__(
        self,
        llm_call: Callable[[str], Awaitable[str]],
    ):
        self._llm_call = llm_call

    async def decompose(
        self,
        goal: str,
        context: Dict[str, Any],
        available_handlers: Set[str],
    ) -> List[SubTask]:
        prompt = self._build_prompt(goal, context, available_handlers)
        raw = await self._llm_call(prompt)
        return self._parse_response(raw, available_handlers)

    # -- internal (stubs — real impl would parse structured LLM output) ------

    @staticmethod
    def _build_prompt(goal: str, context: Dict[str, Any], handlers: Set[str]) -> str:
        return (
            f"You are a task planner.\n"
            f"Goal: {goal}\n"
            f"Context: {context}\n"
            f"Available handlers: {handlers}\n"
            f"Return a JSON list of subtasks with fields: "
            f"id, name, description, handler_name, dependencies, priority."
        )

    @staticmethod
    def _parse_response(raw: str, handlers: Set[str]) -> List[SubTask]:
        """Parse LLM JSON output into SubTasks. Placeholder implementation."""
        import json
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("LLM response was not valid JSON, falling back to empty plan")
            return []
        tasks: List[SubTask] = []
        for item in data:
            handler = item.get("handler_name", "")
            if handler not in handlers:
                logger.warning("Unknown handler '%s' — skipping subtask", handler)
                continue
            tasks.append(SubTask(
                id=item.get("id", str(uuid.uuid4())),
                name=item.get("name", "unnamed"),
                description=item.get("description", ""),
                handler_name=handler,
                dependencies=set(item.get("dependencies", [])),
                priority=TaskPriority(item.get("priority", TaskPriority.MEDIUM)),
            ))
        return tasks


# ---------------------------------------------------------------------------
# PlanBuilder (Builder pattern)
# ---------------------------------------------------------------------------

class PlanBuilder:
    """Fluent builder for ExecutionPlan objects."""

    def __init__(self, goal: str, plan_id: Optional[str] = None):
        self._goal = goal
        self._id = plan_id or str(uuid.uuid4())
        self._tasks: List[SubTask] = []
        self._metadata: Dict[str, Any] = {}

    def add_task(
        self,
        name: str,
        handler_name: str,
        *,
        description: str = "",
        dependencies: Optional[Set[str]] = None,
        priority: TaskPriority = TaskPriority.MEDIUM,
        max_retries: int = 1,
        timeout: Optional[float] = None,
        resources: Optional[List[ResourceEstimate]] = None,
    ) -> PlanBuilder:
        tid = str(uuid.uuid4())
        self._tasks.append(SubTask(
            id=tid,
            name=name,
            description=description,
            handler_name=handler_name,
            dependencies=dependencies or set(),
            priority=priority,
            max_retries=max_retries,
            timeout=timeout,
            resources=resources or [],
        ))
        return self

    def with_metadata(self, key: str, value: Any) -> PlanBuilder:
        self._metadata[key] = value
        return self

    def build(self) -> ExecutionPlan:
        plan = ExecutionPlan(
            id=self._id,
            goal=self._goal,
            subtasks=list(self._tasks),
            metadata=dict(self._metadata),
        )
        # validate
        plan.topological_order()
        # estimate totals
        total: Dict[ResourceKind, float] = {}
        for t in plan.subtasks:
            for r in t.resources:
                total[r.kind] = total.get(r.kind, 0.0) + r.amount
        plan.total_resources = total
        plan.estimated_duration = sum(t.timeout or 30.0 for t in plan.subtasks)  # simplistic
        return plan


# ---------------------------------------------------------------------------
# PlannerAgent
# ---------------------------------------------------------------------------

class PlannerAgent:
    """
    Analyses goals, produces ExecutionPlans (DAGs), and can materialise
    them into WorkflowInstance objects ready for execution.

    Usage:
        planner = PlannerAgent(strategy=RuleBasedPlanningStrategy())
        plan = await planner.create_plan("Build a report from the sales dataset")
        workflow = planner.materialise(plan, handler_registry)
        results = await workflow.run()
    """

    def __init__(
        self,
        strategy: Optional[PlanningStrategy] = None,
    ):
        self._strategy = strategy or RuleBasedPlanningStrategy()

    @property
    def strategy(self) -> PlanningStrategy:
        return self._strategy

    @strategy.setter
    def strategy(self, value: PlanningStrategy) -> None:
        self._strategy = value

    # -- core API -------------------------------------------------------------

    async def create_plan(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        available_handlers: Optional[Set[str]] = None,
    ) -> ExecutionPlan:
        """Decompose *goal* into a full ExecutionPlan."""
        context = context or {}
        available_handlers = available_handlers or set()

        subtasks = await self._strategy.decompose(goal, context, available_handlers)
        if not subtasks:
            raise PlanningError(f"Planner produced no subtasks for goal: {goal}")

        plan = ExecutionPlan(
            id=str(uuid.uuid4()),
            goal=goal,
            subtasks=subtasks,
        )

        # post-processing
        self._optimise_order(plan)
        self._estimate_resources(plan)

        logger.info(
            "Created plan %s with %d subtasks (est. %.1fs)",
            plan.id, len(plan.subtasks), plan.estimated_duration or 0,
        )
        return plan

    def materialise(
        self,
        plan: ExecutionPlan,
        handler_registry: Dict[str, Callable],
        *,
        max_concurrency: int = 0,
    ) -> WorkflowInstance:
        """
        Convert an ExecutionPlan into a runnable WorkflowInstance.

        Args:
            plan: The execution plan.
            handler_registry: mapping of handler_name -> async callable.
            max_concurrency: 0 = unlimited.
        """
        from .workflow_engine import ParallelStrategy

        builder = WorkflowBuilder(workflow_id=plan.id)
        builder.with_strategy(ParallelStrategy(max_concurrency=max_concurrency))

        for task in plan.subtasks:
            handler = handler_registry.get(task.handler_name)
            if handler is None:
                raise PlanningError(
                    f"No handler registered for '{task.handler_name}' "
                    f"(task '{task.name}')"
                )
            builder.add_node(
                node_id=task.id,
                name=task.name,
                handler=handler,
                args=task.args,
                kwargs=task.kwargs,
                dependencies=set(task.dependencies),
                max_retries=task.max_retries,
                timeout=task.timeout,
                metadata=task.metadata,
            )

        return builder.build()

    # -- internal helpers ----------------------------------------------------

    @staticmethod
    def _optimise_order(plan: ExecutionPlan) -> None:
        """Sort subtasks so that dependencies appear before dependents."""
        order = plan.topological_order()
        plan.subtasks = order

    @staticmethod
    def _estimate_resources(plan: ExecutionPlan) -> None:
        total: Dict[ResourceKind, float] = {}
        for t in plan.subtasks:
            for r in t.resources:
                total[r.kind] = total.get(r.kind, 0.0) + r.amount
        plan.total_resources = total


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class PlanningError(RuntimeError):
    """Raised when the planner cannot produce a valid plan."""
