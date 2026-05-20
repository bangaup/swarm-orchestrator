"""
WorkflowEngine — DAG-based workflow execution with parallel execution,
dependency resolution, checkpointing, and rollback support.

Design Patterns:
  - Builder  : WorkflowBuilder constructs DAGs fluently
  - Observer : WorkflowObserver hooks into lifecycle events
  - Strategy : pluggable ExecutionStrategy (sequential / parallel)
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    Tuple,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Domain types
# ---------------------------------------------------------------------------

class NodeStatus(enum.Enum):
    PENDING = "pending"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCESS = "success"
    FAILED = "failed"
    SKIPPED = "skipped"
    CANCELLED = "cancelled"
    ROLLED_BACK = "rolled_back"


class WorkflowStatus(enum.Enum):
    CREATED = "created"
    RUNNING = "running"
    PAUSED = "paused"
    SUCCESS = "success"
    FAILED = "failed"
    CANCELLED = "cancelled"
    ROLLING_BACK = "rolling_back"
    ROLLED_BACK = "rolled_back"


@dataclass
class NodeResult:
    """Outcome of a single node execution."""
    output: Any = None
    error: Optional[BaseException] = None
    started_at: Optional[datetime] = None
    finished_at: Optional[datetime] = None

    @property
    def elapsed(self) -> Optional[float]:
        if self.started_at and self.finished_at:
            return (self.finished_at - self.started_at).total_seconds()
        return None


@dataclass
class WorkflowNode:
    """A single unit of work inside a DAG."""
    id: str
    name: str
    handler: Callable[..., Awaitable[Any]]
    args: Tuple[Any, ...] = ()
    kwargs: Dict[str, Any] = field(default_factory=dict)
    dependencies: Set[str] = field(default_factory=set)
    rollback_handler: Optional[Callable[..., Awaitable[None]]] = None
    max_retries: int = 0
    retry_delay: float = 1.0
    timeout: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    # runtime state
    status: NodeStatus = NodeStatus.PENDING
    result: NodeResult = field(default_factory=NodeResult)
    attempt: int = 0


@dataclass
class CheckpointData:
    """Serialisable snapshot of workflow progress."""
    workflow_id: str
    timestamp: str
    status: str
    node_states: Dict[str, Dict[str, Any]]
    node_outputs: Dict[str, Any]


# ---------------------------------------------------------------------------
# Observer protocol
# ---------------------------------------------------------------------------

class WorkflowObserver(ABC):
    """Observer pattern — subscribe to workflow lifecycle events."""

    @abstractmethod
    async def on_workflow_start(self, workflow_id: str) -> None: ...

    @abstractmethod
    async def on_workflow_end(self, workflow_id: str, status: WorkflowStatus) -> None: ...

    @abstractmethod
    async def on_node_start(self, workflow_id: str, node_id: str) -> None: ...

    @abstractmethod
    async def on_node_end(
        self, workflow_id: str, node_id: str, status: NodeStatus, result: NodeResult
    ) -> None: ...

    @abstractmethod
    async def on_checkpoint(self, workflow_id: str, checkpoint: CheckpointData) -> None: ...


class LoggingObserver(WorkflowObserver):
    """Default observer that logs events."""

    async def on_workflow_start(self, workflow_id: str) -> None:
        logger.info("Workflow %s started", workflow_id)

    async def on_workflow_end(self, workflow_id: str, status: WorkflowStatus) -> None:
        logger.info("Workflow %s ended with status %s", workflow_id, status.value)

    async def on_node_start(self, workflow_id: str, node_id: str) -> None:
        logger.debug("Workflow %s node %s started", workflow_id, node_id)

    async def on_node_end(
        self, workflow_id: str, node_id: str, status: NodeStatus, result: NodeResult
    ) -> None:
        logger.debug(
            "Workflow %s node %s finished: %s (%.2fs)",
            workflow_id, node_id, status.value, result.elapsed or 0,
        )

    async def on_checkpoint(self, workflow_id: str, checkpoint: CheckpointData) -> None:
        logger.debug("Workflow %s checkpoint saved at %s", workflow_id, checkpoint.timestamp)


# ---------------------------------------------------------------------------
# Checkpoint store
# ---------------------------------------------------------------------------

class CheckpointStore:
    """Persists checkpoints to disk as JSON files."""

    def __init__(self, directory: str | Path = "/tmp/swarm_checkpoints"):
        self._dir = Path(directory)
        self._dir.mkdir(parents=True, exist_ok=True)

    async def save(self, checkpoint: CheckpointData) -> Path:
        path = self._dir / f"{checkpoint.workflow_id}_{checkpoint.timestamp}.json"
        data = {
            "workflow_id": checkpoint.workflow_id,
            "timestamp": checkpoint.timestamp,
            "status": checkpoint.status,
            "node_states": checkpoint.node_states,
            "node_outputs": {
                k: str(v) for k, v in checkpoint.node_outputs.items()
            },
        }
        path.write_text(json.dumps(data, indent=2, default=str))
        return path

    async def load_latest(self, workflow_id: str) -> Optional[CheckpointData]:
        pattern = f"{workflow_id}_*.json"
        files = sorted(self._dir.glob(pattern), reverse=True)
        if not files:
            return None
        raw = json.loads(files[0].read_text())
        return CheckpointData(**raw)


# ---------------------------------------------------------------------------
# Execution strategies
# ---------------------------------------------------------------------------

class ExecutionStrategy(ABC):
    """Strategy pattern — decides *how* ready nodes are dispatched."""

    @abstractmethod
    async def execute_nodes(
        self,
        nodes: List[WorkflowNode],
        executor: Callable[[WorkflowNode], Awaitable[None]],
    ) -> None: ...


class ParallelStrategy(ExecutionStrategy):
    """Execute all ready nodes concurrently."""

    def __init__(self, max_concurrency: int = 0):
        self._semaphore = asyncio.Semaphore(max_concurrency) if max_concurrency > 0 else None

    async def execute_nodes(
        self,
        nodes: List[WorkflowNode],
        executor: Callable[[WorkflowNode], Awaitable[None]],
    ) -> None:
        async def _run(node: WorkflowNode) -> None:
            if self._semaphore:
                async with self._semaphore:
                    await executor(node)
            else:
                await executor(node)

        await asyncio.gather(*[_run(n) for n in nodes], return_exceptions=True)


class SequentialStrategy(ExecutionStrategy):
    """Execute ready nodes one at a time (deterministic ordering)."""

    async def execute_nodes(
        self,
        nodes: List[WorkflowNode],
        executor: Callable[[WorkflowNode], Awaitable[None]],
    ) -> None:
        for node in nodes:
            await executor(node)


# ---------------------------------------------------------------------------
# Workflow Builder (Builder pattern)
# ---------------------------------------------------------------------------

class WorkflowBuilder:
    """Fluent builder for constructing a DAG workflow."""

    def __init__(self, workflow_id: Optional[str] = None):
        self._id = workflow_id or str(uuid.uuid4())
        self._nodes: Dict[str, WorkflowNode] = {}
        self._observer: WorkflowObserver = LoggingObserver()
        self._strategy: ExecutionStrategy = ParallelStrategy()
        self._checkpoint_store: Optional[CheckpointStore] = None
        self._auto_checkpoint: bool = False

    # -- configuration ------------------------------------------------------

    def with_observer(self, observer: WorkflowObserver) -> WorkflowBuilder:
        self._observer = observer
        return self

    def with_strategy(self, strategy: ExecutionStrategy) -> WorkflowBuilder:
        self._strategy = strategy
        return self

    def with_checkpoints(
        self, store: Optional[CheckpointStore] = None, auto: bool = True
    ) -> WorkflowBuilder:
        self._checkpoint_store = store or CheckpointStore()
        self._auto_checkpoint = auto
        return self

    # -- node registration --------------------------------------------------

    def add_node(
        self,
        node_id: str,
        name: str,
        handler: Callable[..., Awaitable[Any]],
        *,
        args: Tuple[Any, ...] = (),
        kwargs: Optional[Dict[str, Any]] = None,
        dependencies: Optional[Set[str]] = None,
        rollback: Optional[Callable[..., Awaitable[None]]] = None,
        max_retries: int = 0,
        retry_delay: float = 1.0,
        timeout: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WorkflowBuilder:
        if node_id in self._nodes:
            raise ValueError(f"Duplicate node id: {node_id}")
        self._nodes[node_id] = WorkflowNode(
            id=node_id,
            name=name,
            handler=handler,
            args=args,
            kwargs=kwargs or {},
            dependencies=dependencies or set(),
            rollback_handler=rollback,
            max_retries=max_retries,
            retry_delay=retry_delay,
            timeout=timeout,
            metadata=metadata or {},
        )
        return self

    def depends_on(self, node_id: str, *dep_ids: str) -> WorkflowBuilder:
        """Register edges after nodes exist."""
        node = self._nodes[node_id]
        for dep in dep_ids:
            if dep not in self._nodes:
                raise ValueError(f"Unknown dependency {dep} for node {node_id}")
            node.dependencies.add(dep)
        return self

    def build(self) -> WorkflowInstance:
        self._validate_dag()
        return WorkflowInstance(
            workflow_id=self._id,
            nodes=dict(self._nodes),
            observer=self._observer,
            strategy=self._strategy,
            checkpoint_store=self._checkpoint_store,
            auto_checkpoint=self._auto_checkpoint,
        )

    # -- internal -----------------------------------------------------------

    def _validate_dag(self) -> None:
        """Ensure no cycles and all dependencies exist."""
        ids = set(self._nodes)
        for node in self._nodes.values():
            missing = node.dependencies - ids
            if missing:
                raise ValueError(
                    f"Node {node.id} depends on unknown nodes: {missing}"
                )
        # topological cycle check
        visited: Set[str] = set()
        in_stack: Set[str] = set()
        adj: Dict[str, Set[str]] = defaultdict(set)
        for n in self._nodes.values():
            for dep in n.dependencies:
                adj[dep].add(n.id)

        def _dfs(nid: str) -> None:
            if nid in in_stack:
                raise ValueError(f"Cycle detected involving node: {nid}")
            if nid in visited:
                return
            in_stack.add(nid)
            for child in adj.get(nid, set()):
                _dfs(child)
            in_stack.discard(nid)
            visited.add(nid)

        for nid in self._nodes:
            _dfs(nid)


# ---------------------------------------------------------------------------
# Workflow Instance (runtime)
# ---------------------------------------------------------------------------

class WorkflowInstance:
    """Runtime representation of a workflow — created via WorkflowBuilder.build()."""

    def __init__(
        self,
        workflow_id: str,
        nodes: Dict[str, WorkflowNode],
        observer: WorkflowObserver,
        strategy: ExecutionStrategy,
        checkpoint_store: Optional[CheckpointStore],
        auto_checkpoint: bool,
    ):
        self.id = workflow_id
        self._nodes = nodes
        self._observer = observer
        self._strategy = strategy
        self._checkpoint_store = checkpoint_store
        self._auto_checkpoint = auto_checkpoint
        self._status = WorkflowStatus.CREATED
        self._cancelled = asyncio.Event()
        self._pause_event = asyncio.Event()
        self._pause_event.set()  # not paused initially

    # -- public API ---------------------------------------------------------

    @property
    def status(self) -> WorkflowStatus:
        return self._status

    def get_node(self, node_id: str) -> WorkflowNode:
        return self._nodes[node_id]

    async def cancel(self) -> None:
        self._cancelled.set()
        self._status = WorkflowStatus.CANCELLED

    async def pause(self) -> None:
        self._pause_event.clear()
        self._status = WorkflowStatus.PAUSED

    async def resume(self) -> None:
        self._pause_event.set()
        if self._status == WorkflowStatus.PAUSED:
            self._status = WorkflowStatus.RUNNING

    async def run(self) -> Dict[str, NodeResult]:
        """Execute the full DAG and return node results."""
        self._status = WorkflowStatus.RUNNING
        await self._observer.on_workflow_start(self.id)

        completed: Set[str] = set()
        results: Dict[str, NodeResult] = {}

        try:
            while True:
                await self._pause_event.wait()
                if self._cancelled.is_set():
                    break

                ready = self._get_ready_nodes(completed)
                if not ready:
                    # check if we are done or stuck
                    if len(completed) == len(self._nodes):
                        break
                    running = [
                        n for n in self._nodes.values()
                        if n.status == NodeStatus.RUNNING
                    ]
                    if not running:
                        # deadlocked or all remaining failed
                        self._status = WorkflowStatus.FAILED
                        raise WorkflowDeadlockError(
                            "No runnable nodes but workflow is not complete"
                        )
                    await asyncio.sleep(0.05)
                    continue

                await self._strategy.execute_nodes(ready, self._execute_node)

                # collect finished
                for node in ready:
                    if node.status == NodeStatus.SUCCESS:
                        completed.add(node.id)
                        results[node.id] = node.result
                    elif node.status == NodeStatus.FAILED:
                        # propagate skip to dependents
                        self._mark_dependents_skipped(node.id, completed)
                        completed.add(node.id)
                        results[node.id] = node.result

                if self._auto_checkpoint and self._checkpoint_store:
                    await self._save_checkpoint()

            # final status
            if self._cancelled.is_set():
                self._status = WorkflowStatus.CANCELLED
            elif all(
                self._nodes[nid].status == NodeStatus.SUCCESS for nid in completed
            ) and len(completed) == len(self._nodes):
                self._status = WorkflowStatus.SUCCESS
            else:
                self._status = WorkflowStatus.FAILED

        except Exception:
            self._status = WorkflowStatus.FAILED
            raise
        finally:
            await self._observer.on_workflow_end(self.id, self._status)

        return results

    async def rollback(self) -> None:
        """Execute rollback handlers for completed nodes in reverse order."""
        self._status = WorkflowStatus.ROLLING_BACK
        completed = sorted(
            (n for n in self._nodes.values() if n.status == NodeStatus.SUCCESS),
            key=lambda n: n.result.finished_at or datetime.min.replace(tzinfo=timezone.utc),
            reverse=True,
        )
        for node in completed:
            if node.rollback_handler:
                try:
                    await node.rollback_handler(*node.args, **node.kwargs, result=node.result.output)
                    node.status = NodeStatus.ROLLED_BACK
                    logger.info("Rolled back node %s", node.id)
                except Exception as exc:
                    logger.error("Rollback failed for node %s: %s", node.id, exc)
        self._status = WorkflowStatus.ROLLED_BACK

    async def restore_from_checkpoint(self, checkpoint: CheckpointData) -> Set[str]:
        """Restore node states from a checkpoint; returns set of already-completed ids."""
        completed: Set[str] = set()
        for node_id, state in checkpoint.node_states.items():
            if node_id in self._nodes:
                node = self._nodes[node_id]
                node.status = NodeStatus(state["status"])
                if node.status == NodeStatus.SUCCESS:
                    completed.add(node_id)
                node.result = NodeResult(
                    output=checkpoint.node_outputs.get(node_id),
                    started_at=datetime.fromisoformat(state["started_at"]) if state.get("started_at") else None,
                    finished_at=datetime.fromisoformat(state["finished_at"]) if state.get("finished_at") else None,
                )
        return completed

    # -- internal -----------------------------------------------------------

    def _get_ready_nodes(self, completed: Set[str]) -> List[WorkflowNode]:
        ready = []
        for node in self._nodes.values():
            if node.status != NodeStatus.PENDING:
                continue
            if node.dependencies <= completed:
                ready.append(node)
        return ready

    async def _execute_node(self, node: WorkflowNode) -> None:
        await self._observer.on_node_start(self.id, node.id)
        node.status = NodeStatus.RUNNING
        node.result.started_at = datetime.now(timezone.utc)

        for attempt in range(1, node.max_retries + 2):
            node.attempt = attempt
            try:
                coro = node.handler(*node.args, **node.kwargs)
                if node.timeout:
                    output = await asyncio.wait_for(coro, timeout=node.timeout)
                else:
                    output = await coro
                node.result.output = output
                node.result.finished_at = datetime.now(timezone.utc)
                node.status = NodeStatus.SUCCESS
                await self._observer.on_node_end(self.id, node.id, NodeStatus.SUCCESS, node.result)
                return
            except asyncio.CancelledError:
                node.status = NodeStatus.CANCELLED
                node.result.finished_at = datetime.now(timezone.utc)
                raise
            except Exception as exc:
                node.result.error = exc
                logger.warning(
                    "Node %s attempt %d/%d failed: %s",
                    node.id, attempt, node.max_retries + 1, exc,
                )
                if attempt <= node.max_retries:
                    await asyncio.sleep(node.retry_delay * attempt)
                else:
                    node.status = NodeStatus.FAILED
                    node.result.finished_at = datetime.now(timezone.utc)
                    await self._observer.on_node_end(self.id, node.id, NodeStatus.FAILED, node.result)

    def _mark_dependents_skipped(self, failed_id: str, completed: Set[str]) -> None:
        """Walk the DAG downstream and skip every transitive dependent."""
        queue = [failed_id]
        while queue:
            fid = queue.pop()
            for node in self._nodes.values():
                if fid in node.dependencies and node.status == NodeStatus.PENDING:
                    node.status = NodeStatus.SKIPPED
                    completed.add(node.id)
                    queue.append(node.id)

    async def _save_checkpoint(self) -> None:
        checkpoint = CheckpointData(
            workflow_id=self.id,
            timestamp=datetime.now(timezone.utc).isoformat(),
            status=self._status.value,
            node_states={
                nid: {
                    "status": n.status.value,
                    "started_at": n.result.started_at.isoformat() if n.result.started_at else None,
                    "finished_at": n.result.finished_at.isoformat() if n.result.finished_at else None,
                }
                for nid, n in self._nodes.items()
            },
            node_outputs={
                nid: n.result.output for nid, n in self._nodes.items() if n.result.output is not None
            },
        )
        await self._checkpoint_store.save(checkpoint)
        await self._observer.on_checkpoint(self.id, checkpoint)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class WorkflowDeadlockError(RuntimeError):
    """Raised when no nodes can run but the workflow isn't complete."""
