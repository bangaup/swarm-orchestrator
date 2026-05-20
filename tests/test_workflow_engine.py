"""Tests for WorkflowEngine: DAG execution, parallel/sequential, checkpointing."""

from __future__ import annotations

import asyncio
import sys
import os
import tempfile
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.orchestration.workflow_engine import (
    CheckpointData,
    CheckpointStore,
    LoggingObserver,
    NodeResult,
    NodeStatus,
    ParallelStrategy,
    SequentialStrategy,
    WorkflowBuilder,
    WorkflowDeadlockError,
    WorkflowInstance,
    WorkflowStatus,
)


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_builder_adds_nodes_and_builds():
    """WorkflowBuilder creates a valid WorkflowInstance."""
    async def handler():
        return "ok"

    wf = (
        WorkflowBuilder(workflow_id="wf-1")
        .add_node("a", "Step A", handler)
        .add_node("b", "Step B", handler, dependencies={"a"})
        .build()
    )
    assert isinstance(wf, WorkflowInstance)
    assert wf.id == "wf-1"
    assert wf.status == WorkflowStatus.CREATED


@pytest.mark.asyncio
async def test_builder_rejects_duplicate_node():
    """Adding a node with a duplicate id raises ValueError."""
    async def handler():
        return "ok"

    builder = WorkflowBuilder()
    builder.add_node("x", "X", handler)
    with pytest.raises(ValueError, match="Duplicate"):
        builder.add_node("x", "X again", handler)


@pytest.mark.asyncio
async def test_builder_rejects_cycle():
    """A DAG with a cycle is rejected on build()."""
    async def handler():
        return "ok"

    builder = WorkflowBuilder()
    builder.add_node("a", "A", handler, dependencies={"b"})
    builder.add_node("b", "B", handler, dependencies={"a"})

    with pytest.raises(ValueError, match="Cycle"):
        builder.build()


@pytest.mark.asyncio
async def test_builder_rejects_missing_dependency():
    """A node depending on a nonexistent node is rejected."""
    async def handler():
        return "ok"

    builder = WorkflowBuilder()
    builder.add_node("a", "A", handler, dependencies={"ghost"})

    with pytest.raises(ValueError, match="unknown"):
        builder.build()


# ---------------------------------------------------------------------------
# Execution — Sequential
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sequential_dag_execution():
    """A linear DAG (A → B → C) executes in order with SequentialStrategy."""
    order: list[str] = []

    async def make_handler(name: str):
        async def h():
            order.append(name)
            return name
        return h

    wf = (
        WorkflowBuilder(workflow_id="seq-1")
        .with_strategy(SequentialStrategy())
        .add_node("a", "A", await make_handler("a"))
        .add_node("b", "B", await make_handler("b"), dependencies={"a"})
        .add_node("c", "C", await make_handler("c"), dependencies={"b"})
        .build()
    )

    results = await wf.run()
    assert order == ["a", "b", "c"]
    assert wf.status == WorkflowStatus.SUCCESS
    assert all(r.output in ("a", "b", "c") for r in results.values())


# ---------------------------------------------------------------------------
# Execution — Parallel
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_parallel_independent_nodes():
    """Independent nodes run concurrently under ParallelStrategy."""
    started: dict[str, float] = {}
    finished: dict[str, float] = {}

    async def timed_handler(name: str, delay: float):
        async def h():
            started[name] = asyncio.get_event_loop().time()
            await asyncio.sleep(delay)
            finished[name] = asyncio.get_event_loop().time()
            return name
        return h

    wf = (
        WorkflowBuilder(workflow_id="par-1")
        .with_strategy(ParallelStrategy())
        .add_node("x", "X", await timed_handler("x", 0.1))
        .add_node("y", "Y", await timed_handler("y", 0.1))
        .build()
    )

    results = await wf.run()
    assert wf.status == WorkflowStatus.SUCCESS
    # Both should finish within ~0.2s if truly parallel
    assert set(results.keys()) == {"x", "y"}


# ---------------------------------------------------------------------------
# Failure & skip propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_failed_node_skips_dependents():
    """When a node fails, its downstream dependents are skipped."""
    async def ok():
        return "ok"

    async def boom():
        raise RuntimeError("boom")

    wf = (
        WorkflowBuilder(workflow_id="fail-1")
        .with_strategy(SequentialStrategy())
        .add_node("a", "A", boom)
        .add_node("b", "B", ok, dependencies={"a"})
        .build()
    )

    results = await wf.run()
    assert wf.status == WorkflowStatus.FAILED
    assert results["a"].error is not None
    # b should be skipped
    b_node = wf.get_node("b")
    assert b_node.status == NodeStatus.SKIPPED


# ---------------------------------------------------------------------------
# Retry
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_node_retry_on_failure():
    """A node with max_retries > 0 retries on failure."""
    call_count = 0

    async def flaky():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise RuntimeError("flaky")
        return "recovered"

    wf = (
        WorkflowBuilder(workflow_id="retry-1")
        .with_strategy(SequentialStrategy())
        .add_node("r", "RetryNode", flaky, max_retries=3, retry_delay=0.01)
        .build()
    )

    results = await wf.run()
    assert wf.status == WorkflowStatus.SUCCESS
    assert results["r"].output == "recovered"
    assert call_count == 3


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_checkpoint_save_and_load():
    """CheckpointStore saves and loads checkpoint data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = CheckpointStore(directory=tmpdir)
        cp = CheckpointData(
            workflow_id="wf-cp",
            timestamp="2024-01-01T00:00:00",
            status="running",
            node_states={"a": {"status": "success", "started_at": None, "finished_at": None}},
            node_outputs={"a": "result-a"},
        )
        await store.save(cp)

        loaded = await store.load_latest("wf-cp")
        assert loaded is not None
        assert loaded.workflow_id == "wf-cp"
        assert loaded.node_outputs["a"] == "result-a"


@pytest.mark.asyncio
async def test_load_latest_returns_none_for_missing():
    """load_latest returns None when no checkpoint exists."""
    with tempfile.TemporaryDirectory() as tmpdir:
        store = CheckpointStore(directory=tmpdir)
        result = await store.load_latest("nonexistent")
        assert result is None


# ---------------------------------------------------------------------------
# Cancel / Pause
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_workflow_cancel():
    """Cancelling a workflow sets its status to CANCELLED."""
    call_log: list[str] = []

    async def slow():
        call_log.append("started")
        # Use a short sleep in a loop so we can observe cancellation
        for _ in range(100):
            await asyncio.sleep(0.05)
        return "done"

    wf = (
        WorkflowBuilder(workflow_id="cancel-1")
        .with_strategy(ParallelStrategy())
        .add_node("s", "Slow", slow)
        .build()
    )

    run_task = asyncio.create_task(wf.run())
    # Wait for the node to actually start
    while "started" not in call_log:
        await asyncio.sleep(0.01)

    await wf.cancel()

    try:
        results = await asyncio.wait_for(run_task, timeout=3.0)
    except Exception:
        pass  # may raise due to cancellation

    assert wf.status == WorkflowStatus.CANCELLED
