"""Tests for TaskQueue: enqueue/dequeue, priority ordering, retry, timeout."""

from __future__ import annotations

import asyncio
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.agent_state import TaskDefinition, TaskPriority, TaskStatus
from src.core.task_queue import TaskQueue, TaskNotFoundError


# ---------------------------------------------------------------------------
# Enqueue / Dequeue basics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_enqueue_dequeue_single():
    """A single enqueued task can be dequeued."""
    q = TaskQueue()
    task = TaskDefinition(task_type="test", payload={"x": 1})
    tid = await q.enqueue(task)
    assert tid == task.task_id

    dequeued = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    assert dequeued.task_id == tid
    assert dequeued.status == TaskStatus.CLAIMED


@pytest.mark.asyncio
async def test_priority_ordering():
    """Tasks are dequeued in priority order (lowest value = highest priority)."""
    q = TaskQueue()
    low = TaskDefinition(task_type="test", priority=TaskPriority.LOW, payload={})
    high = TaskDefinition(task_type="test", priority=TaskPriority.HIGH, payload={})
    critical = TaskDefinition(task_type="test", priority=TaskPriority.CRITICAL, payload={})

    # Enqueue in low → high → critical order
    await q.enqueue(low)
    await q.enqueue(high)
    await q.enqueue(critical)

    first = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    assert first.task_id == critical.task_id

    second = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    assert second.task_id == high.task_id

    third = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    assert third.task_id == low.task_id


@pytest.mark.asyncio
async def test_enqueue_many():
    """enqueue_many enqueues all tasks and returns their ids."""
    q = TaskQueue()
    tasks = [
        TaskDefinition(task_type="test", payload={"i": i})
        for i in range(5)
    ]
    ids = await q.enqueue_many(tasks)
    assert len(ids) == 5
    assert q.total_count == 5
    assert q.pending_count == 5


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancel_pending_task():
    """A pending task can be cancelled."""
    q = TaskQueue()
    task = TaskDefinition(task_type="test", payload={})
    await q.enqueue(task)

    cancelled = await q.cancel(task.task_id)
    assert cancelled is True
    # The task should now be terminal
    t = await q.get_task(task.task_id)
    assert t.status == TaskStatus.CANCELLED


@pytest.mark.asyncio
async def test_cancel_nonexistent_task():
    """Cancelling a nonexistent task returns False."""
    q = TaskQueue()
    result = await q.cancel("nonexistent-id")
    assert result is False


# ---------------------------------------------------------------------------
# Status & introspection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_task_not_found():
    """get_task raises TaskNotFoundError for unknown ids."""
    q = TaskQueue()
    with pytest.raises(TaskNotFoundError):
        await q.get_task("missing-id")


@pytest.mark.asyncio
async def test_mark_complete_fires_callback():
    """mark_complete updates status and fires on_complete callback."""
    q = TaskQueue()
    completed_tasks: list[TaskDefinition] = []

    async def on_complete(t: TaskDefinition) -> None:
        completed_tasks.append(t)

    q.set_callbacks(on_complete=on_complete)

    task = TaskDefinition(task_type="test", payload={})
    await q.enqueue(task)
    # Dequeue to move to CLAIMED
    dequeued = await asyncio.wait_for(q.dequeue(), timeout=1.0)

    await q.mark_complete(dequeued.task_id)
    assert len(completed_tasks) == 1
    assert completed_tasks[0].task_id == task.task_id


@pytest.mark.asyncio
async def test_retry_on_failure():
    """mark_failed retries the task if retries remain."""
    q = TaskQueue(retry_backoff_base_s=0.01)
    task = TaskDefinition(task_type="test", payload={}, max_retries=2)
    await q.enqueue(task)

    dequeued = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    # Simulate the agent marking the task as FAILED (which can_retry requires)
    await q.update_status(dequeued.task_id, TaskStatus.FAILED)
    await q.mark_failed(dequeued.task_id, error="oops")

    # Should be re-enqueued as PENDING with retry_count incremented
    t = await q.get_task(task.task_id)
    assert t.retry_count == 1
    assert t.status == TaskStatus.PENDING

    # Dequeue again — same task comes back
    dequeued2 = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    assert dequeued2.task_id == task.task_id


@pytest.mark.asyncio
async def test_drain_completed():
    """drain_completed removes terminal tasks from tracking."""
    q = TaskQueue()
    task = TaskDefinition(task_type="test", payload={})
    await q.enqueue(task)

    dequeued = await asyncio.wait_for(q.dequeue(), timeout=1.0)
    await q.mark_complete(dequeued.task_id)

    drained = await q.drain_completed()
    assert len(drained) == 1
    assert drained[0].task_id == task.task_id
    assert q.total_count == 0


@pytest.mark.asyncio
async def test_snapshot():
    """snapshot returns counts dict."""
    q = TaskQueue()
    t1 = TaskDefinition(task_type="a", payload={})
    t2 = TaskDefinition(task_type="b", payload={})
    await q.enqueue(t1)
    await q.enqueue(t2)

    snap = q.snapshot()
    assert snap["total"] == 2
    assert snap["counts"]["pending"] == 2
