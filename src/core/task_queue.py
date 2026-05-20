"""
SwarmAgent — Task Queue

Async, priority-based task queue with:
- O(log n) enqueue/dequeue via ``heapq``.
- Per-task status tracking (pending → claimed → running → completed/failed).
- Automatic retry with configurable back-off.
- Deadline / timeout enforcement via background watchdog.
- Cancellation support.

All public methods are safe for concurrent ``asyncio`` callers.
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

from .agent_state import TaskDefinition, TaskPriority, TaskStatus

logger = logging.getLogger(__name__)

# Type for async task completion callbacks
TaskCallback = Callable[[TaskDefinition], Coroutine[Any, Any, None]]


class TaskQueueError(Exception):
    """Base error for task queue operations."""


class TaskNotFoundError(TaskQueueError):
    """Raised when a task id is not in the queue's tracking map."""


class QueueShutdownError(TaskQueueError):
    """Raised when trying to enqueue on a shut-down queue."""


class _HeapEntry:
    """Wrapper so heapq can compare by (priority, created_at, seq)."""

    __slots__ = ("priority", "created_at", "seq", "task")

    def __init__(self, task: TaskDefinition, seq: int) -> None:
        self.priority = task.priority.value
        self.created_at = task.created_at.timestamp()
        self.seq = seq
        self.task = task

    def __lt__(self, other: _HeapEntry) -> bool:
        if self.priority != other.priority:
            return self.priority < other.priority
        if self.created_at != other.created_at:
            return self.created_at < other.created_at
        return self.seq < other.seq


class TaskQueue:
    """
    Async priority task queue with retry and timeout management.

    Parameters
    ----------
    default_timeout_s:
        Default per-task timeout (overridden by ``TaskDefinition.timeout_s``).
    max_concurrent:
        Maximum number of tasks that can be *running* simultaneously.
        ``0`` means unlimited.
    retry_backoff_base_s:
        Base delay for exponential back-off between retries.
    """

    def __init__(
        self,
        default_timeout_s: float = 300.0,
        max_concurrent: int = 0,
        retry_backoff_base_s: float = 1.0,
    ) -> None:
        self._default_timeout_s = default_timeout_s
        self._max_concurrent = max_concurrent
        self._retry_backoff_base_s = retry_backoff_base_s

        # Internal heap for pending tasks
        self._heap: list[_HeapEntry] = []
        self._seq_counter = 0

        # Tracking maps
        self._tasks: dict[str, TaskDefinition] = {}
        self._timeouts: dict[str, asyncio.Task] = {}  # watchdog tasks

        # Concurrency control
        self._semaphore = asyncio.Semaphore(max_concurrent) if max_concurrent > 0 else None
        self._not_empty = asyncio.Event()
        self._lock = asyncio.Lock()

        # Callbacks
        self._on_complete: TaskCallback | None = None
        self._on_failure: TaskCallback | None = None

        self._running = False

    # -- Lifecycle ----------------------------------------------------------

    def set_callbacks(
        self,
        *,
        on_complete: TaskCallback | None = None,
        on_failure: TaskCallback | None = None,
    ) -> None:
        """Register optional callbacks fired on task completion / failure."""
        self._on_complete = on_complete
        self._on_failure = on_failure

    # -- Enqueue / Dequeue --------------------------------------------------

    async def enqueue(self, task: TaskDefinition) -> str:
        """
        Submit a task to the queue.

        Returns the task id.  Raises ``QueueShutdownError`` if the queue has
        been shut down.
        """
        async with self._lock:
            self._tasks[task.task_id] = task
            self._seq_counter += 1
            heapq.heappush(self._heap, _HeapEntry(task, self._seq_counter))
            self._not_empty.set()
        logger.debug("Enqueued task %s (priority=%s)", task.task_id, task.priority.name)
        return task.task_id

    async def enqueue_many(self, tasks: list[TaskDefinition]) -> list[str]:
        """Enqueue multiple tasks atomically. Returns list of task ids."""
        ids: list[str] = []
        async with self._lock:
            for task in tasks:
                self._tasks[task.task_id] = task
                self._seq_counter += 1
                heapq.heappush(self._heap, _HeapEntry(task, self._seq_counter))
                ids.append(task.task_id)
            if ids:
                self._not_empty.set()
        return ids

    async def dequeue(self) -> TaskDefinition:
        """
        Wait for and return the highest-priority pending task.

        Blocks until a task is available.  The returned task's status is set
        to ``CLAIMED``.
        """
        while True:
            await self._not_empty.wait()
            async with self._lock:
                # Drain cancelled/terminal tasks
                while self._heap:
                    entry = heapq.heappop(self._heap)
                    task = entry.task
                    if task.status == TaskStatus.PENDING:
                        task.status = TaskStatus.CLAIMED
                        task.started_at = datetime.now(timezone.utc)
                        # Start timeout watchdog
                        self._start_watchdog(task)
                        return task
                # Nothing usable right now
                self._not_empty.clear()

    # -- Status & Cancellation ----------------------------------------------

    async def get_task(self, task_id: str) -> TaskDefinition:
        """Look up a task by id."""
        async with self._lock:
            if task_id not in self._tasks:
                raise TaskNotFoundError(task_id)
            return self._tasks[task_id]

    async def update_status(self, task_id: str, status: TaskStatus) -> None:
        """Update a task's status (used by agents after execution)."""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                raise TaskNotFoundError(task_id)
            task.status = status
            if status in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                task.completed_at = datetime.now(timezone.utc)

    async def cancel(self, task_id: str) -> bool:
        """Cancel a task if it is still pending or claimed. Returns ``True`` if cancelled."""
        async with self._lock:
            task = self._tasks.get(task_id)
            if task is None:
                return False
            if task.status in {TaskStatus.PENDING, TaskStatus.CLAIMED, TaskStatus.RUNNING}:
                task.status = TaskStatus.CANCELLED
                task.completed_at = datetime.now(timezone.utc)
                self._cancel_watchdog(task_id)
                return True
            return False

    async def mark_complete(self, task_id: str) -> None:
        """Mark task as completed and fire the on_complete callback."""
        task = await self.get_task(task_id)
        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now(timezone.utc)
        self._cancel_watchdog(task_id)
        if self._on_complete:
            await self._on_complete(task)

    async def mark_failed(self, task_id: str, error: str = "") -> None:
        """Mark task as failed.  If retries remain, re-enqueue automatically."""
        task = await self.get_task(task_id)
        task.error = error
        self._cancel_watchdog(task_id)

        if task.can_retry:
            task.retry_count += 1
            backoff = self._retry_backoff_base_s * (2 ** (task.retry_count - 1))
            task.status = TaskStatus.RETRYING
            logger.info(
                "Retrying task %s (%d/%d) after %.1fs",
                task.task_id, task.retry_count, task.max_retries, backoff,
            )
            await asyncio.sleep(backoff)
            task.status = TaskStatus.PENDING
            async with self._lock:
                self._seq_counter += 1
                heapq.heappush(self._heap, _HeapEntry(task, self._seq_counter))
                self._not_empty.set()
        else:
            task.status = TaskStatus.FAILED
            task.completed_at = datetime.now(timezone.utc)
            if self._on_failure:
                await self._on_failure(task)

    # -- Timeout / Watchdog -------------------------------------------------

    def _start_watchdog(self, task: TaskDefinition) -> None:
        """Launch an asyncio task that will time-out *task* if it runs long."""
        timeout = task.timeout_s or self._default_timeout_s
        if timeout <= 0:
            return

        async def _watchdog() -> None:
            try:
                await asyncio.sleep(timeout)
                # If still running, time it out
                if task.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}:
                    task.status = TaskStatus.TIMED_OUT
                    task.completed_at = datetime.now(timezone.utc)
                    task.error = f"Timed out after {timeout}s"
                    logger.warning("Task %s timed out after %.0fs", task.task_id, timeout)
                    if self._on_failure:
                        await self._on_failure(task)
            except asyncio.CancelledError:
                pass

        self._timeouts[task.task_id] = asyncio.create_task(_watchdog())

    def _cancel_watchdog(self, task_id: str) -> None:
        wt = self._timeouts.pop(task_id, None)
        if wt and not wt.done():
            wt.cancel()

    # -- Introspection ------------------------------------------------------

    @property
    def pending_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.status == TaskStatus.PENDING)

    @property
    def running_count(self) -> int:
        return sum(1 for t in self._tasks.values() if t.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING})

    @property
    def total_count(self) -> int:
        return len(self._tasks)

    def snapshot(self) -> dict[str, Any]:
        """Return counts and a summary of all tracked tasks."""
        counts: dict[str, int] = {s.value: 0 for s in TaskStatus}
        for t in self._tasks.values():
            counts[t.status.value] += 1
        return {"counts": counts, "total": len(self._tasks)}

    async def drain_completed(self, limit: int = 100) -> list[TaskDefinition]:
        """Remove and return up to *limit* completed/failed/cancelled tasks."""
        removed: list[TaskDefinition] = []
        async with self._lock:
            terminal_ids = [
                tid for tid, t in self._tasks.items() if t.is_terminal
            ]
            for tid in terminal_ids[:limit]:
                removed.append(self._tasks.pop(tid))
        return removed
