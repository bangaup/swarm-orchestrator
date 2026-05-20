#!/usr/bin/env python3
"""
Multi-Agent Workflow Example
=============================

Demonstrates a complex multi-agent collaboration using the workflow engine
with a DAG of dependent tasks, parallel execution, rollback support,
and checkpointing.

Scenario: Automated code review pipeline
  1. Research agent gathers context (docs, style guides)
  2. Coder agent generates code (depends on step 1)
  3. In parallel:
     a. Reviewer agent reviews the code (depends on step 2)
     b. Tester agent generates tests (depends on step 2)
  4. Executor agent deploys (depends on steps 3a and 3b)
  5. If deploy fails, rollback is triggered

Run:
    python examples/multi_agent_workflow.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.orchestration.swarm_orchestrator import (
    AgentCapability,
    SwarmOrchestrator,
    OrchestratorObserver,
    OrchestrationResult,
    RetryPolicy,
)
from src.orchestration.planner_agent import ExecutionPlan, SubTask, TaskPriority
from src.orchestration.workflow_engine import (
    CheckpointStore,
    LoggingObserver,
    NodeResult,
    ParallelStrategy,
    WorkflowBuilder,
    WorkflowObserver,
    WorkflowStatus,
)


# ---------------------------------------------------------------------------
# Shared state for the pipeline
# ---------------------------------------------------------------------------

pipeline_state: dict = {
    "context": None,
    "code": None,
    "review": None,
    "tests": None,
    "deployed": False,
}


# ---------------------------------------------------------------------------
# Agent handler functions
# ---------------------------------------------------------------------------


async def research_handler(subtask, **kwargs):
    """Gather project context: docs, coding standards, dependencies."""
    print("  [Researcher] Gathering project context...")
    await asyncio.sleep(0.15)
    context = {
        "language": "python",
        "framework": "fastapi",
        "style_guide": "PEP 8",
        "dependencies": ["fastapi", "uvicorn", "pydantic"],
        "docs": "https://fastapi.tiangolo.com/",
    }
    pipeline_state["context"] = context
    return {"context": context, "sources_checked": 5}


async def code_gen_handler(subtask, **kwargs):
    """Generate code based on gathered context."""
    print("  [Coder] Generating code...")
    ctx = pipeline_state.get("context", {})
    framework = ctx.get("framework", "python")
    await asyncio.sleep(0.2)

    code = '''
from fastapi import FastAPI

app = FastAPI(title="SwarmAgent API")

@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "0.1.0"}

@app.get("/agents")
async def list_agents():
    return {"agents": ["coder", "reviewer", "tester"]}

@app.post("/orchestrate")
async def orchestrate(goal: str):
    return {"goal": goal, "status": "submitted"}
'''
    pipeline_state["code"] = code
    return {"code": code.strip(), "framework": framework, "lines": len(code.strip().splitlines())}


async def review_handler(subtask, **kwargs):
    """Review the generated code for quality and correctness."""
    print("  [Reviewer] Reviewing code...")
    code = pipeline_state.get("code", "")
    await asyncio.sleep(0.15)

    review = {
        "verdict": "approve_with_comments",
        "score": 8.7,
        "comments": [
            "Good structure and naming",
            "Consider adding input validation",
            "Add error handling for edge cases",
        ],
        "issues": [],
    }
    pipeline_state["review"] = review
    return review


async def test_gen_handler(subtask, **kwargs):
    """Generate and run tests for the code."""
    print("  [Tester] Generating and running tests...")
    code = pipeline_state.get("code", "")
    await asyncio.sleep(0.18)

    test_results = {
        "test_file": "test_api.py",
        "tests_generated": 8,
        "tests_passed": 8,
        "tests_failed": 0,
        "coverage_pct": 92.3,
        "test_code": '''
import pytest
from fastapi.testclient import TestClient

def test_health_check(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_list_agents(client):
    response = client.get("/agents")
    assert response.status_code == 200
    assert "agents" in response.json()
'''.strip(),
    }
    pipeline_state["tests"] = test_results
    return test_results


async def deploy_handler(subtask, **kwargs):
    """Deploy the code (simulated)."""
    print("  [Executor] Deploying application...")
    review = pipeline_state.get("review", {})
    tests = pipeline_state.get("tests", {})

    # Simulate deployment gate checks
    if review.get("score", 0) < 7.0:
        raise RuntimeError(f"Review score too low: {review.get('score')}")

    if tests.get("tests_failed", 0) > 0:
        raise RuntimeError(f"Tests failing: {tests.get('tests_failed')} failures")

    await asyncio.sleep(0.1)
    pipeline_state["deployed"] = True
    return {
        "url": "https://swarm-agent-api.example.com",
        "version": "0.1.0",
        "status": "deployed",
    }


async def rollback_deploy(**kwargs):
    """Rollback a failed deployment."""
    print("  [Executor] Rolling back deployment...")
    pipeline_state["deployed"] = False
    print("  [Executor] Rollback complete.")


# ---------------------------------------------------------------------------
# Custom observer for detailed pipeline monitoring
# ---------------------------------------------------------------------------


class PipelineObserver(OrchestratorObserver):
    """Logs orchestrator events with pipeline-specific context."""

    async def on_orchestration_start(self, orch_id, goal):
        print(f"\n  [Observer] Pipeline started: {goal}")

    async def on_plan_created(self, orch_id, plan):
        print(f"  [Observer] Plan created with {len(plan.subtasks)} steps:")
        for st in plan.subtasks:
            deps = f" (deps: {st.dependencies})" if st.dependencies else ""
            print(f"    • {st.name}{deps}")

    async def on_subtask_assigned(self, orch_id, subtask, agent_id):
        print(f"  [Observer] Assigned '{subtask.name}' → agent {agent_id[:8]}")

    async def on_subtask_complete(self, orch_id, subtask, result):
        print(f"  [Observer] Completed '{subtask.name}' ✓")

    async def on_subtask_failed(self, orch_id, subtask, error):
        print(f"  [Observer] Failed '{subtask.name}' ✗: {error}")

    async def on_orchestration_end(self, orch_id, result):
        status = "✓ SUCCESS" if result.success else "✗ FAILED"
        print(f"\n  [Observer] Pipeline finished: {status} ({result.elapsed:.2f}s)")


# ---------------------------------------------------------------------------
# Main — Build and run the workflow DAG
# ---------------------------------------------------------------------------


async def run_with_orchestrator():
    """Use SwarmOrchestrator for automatic planning + distribution."""

    print("\n" + "=" * 60)
    print("Multi-Agent Workflow — Orchestrated Mode")
    print("=" * 60)

    orchestrator = SwarmOrchestrator(
        observer=PipelineObserver(),
        retry_policy=RetryPolicy(max_retries=1, backoff_base=0.5),
        max_concurrency=4,
    )

    # Register agents
    orchestrator.register_agent("researcher", research_handler,
        AgentCapability(handler_names={"research", "context_gathering"}))
    orchestrator.register_agent("coder", code_gen_handler,
        AgentCapability(handler_names={"code_generation"}, max_concurrency=2))
    orchestrator.register_agent("reviewer", review_handler,
        AgentCapability(handler_names={"code_review"}))
    orchestrator.register_agent("tester", test_gen_handler,
        AgentCapability(handler_names={"test_generation", "test_execution"}))
    orchestrator.register_agent("executor", deploy_handler,
        AgentCapability(handler_names={"deployment"}))

    result = await orchestrator.orchestrate(
        goal="Build, review, test, and deploy a FastAPI health-check service",
        context={
            "requirements": [
                "Health check endpoint",
                "Agent listing endpoint",
                "Orchestration submission endpoint",
            ],
            "quality_gate": {"min_review_score": 7.0, "min_coverage": 80},
        },
    )

    print(f"\n  Status:  {result.workflow_status.value}")
    print(f"  Success: {result.success}")
    print(f"  Elapsed: {result.elapsed:.3f}s")
    print(f"  Nodes:   {len(result.node_results)}")

    return result


async def run_manual_workflow():
    """Build a workflow DAG manually with WorkflowBuilder."""

    print("\n" + "=" * 60)
    print("Multi-Agent Workflow — Manual DAG Mode")
    print("=" * 60)
    print()

    # Build the DAG:
    #
    #   [research] ──▶ [codegen] ──┬──▶ [review] ──┐
    #                              │               ├──▶ [deploy]
    #                              └──▶ [testing] ─┘

    checkpoint_store = CheckpointStore("/tmp/swarm_demo_checkpoints")

    workflow = (
        WorkflowBuilder("code-pipeline-demo")
        .with_strategy(ParallelStrategy(max_concurrency=4))
        .with_checkpoints(checkpoint_store, auto=True)
        .with_observer(LoggingObserver())
        # Step 1: Research (no dependencies)
        .add_node(
            node_id="research",
            name="Gather Context",
            handler=research_handler,
            max_retries=2,
        )
        # Step 2: Code generation (depends on research)
        .add_node(
            node_id="codegen",
            name="Generate Code",
            handler=code_gen_handler,
            dependencies={"research"},
            max_retries=1,
        )
        # Step 3a: Review (depends on codegen)
        .add_node(
            node_id="review",
            name="Code Review",
            handler=review_handler,
            dependencies={"codegen"},
        )
        # Step 3b: Testing (depends on codegen) — runs in parallel with review
        .add_node(
            node_id="testing",
            name="Generate & Run Tests",
            handler=test_gen_handler,
            dependencies={"codegen"},
        )
        # Step 4: Deploy (depends on both review AND testing)
        .add_node(
            node_id="deploy",
            name="Deploy Application",
            handler=deploy_handler,
            rollback=rollback_deploy,
            dependencies={"review", "testing"},
            max_retries=2,
            timeout=30.0,
            metadata={"environment": "staging"},
        )
        .build()
    )

    print("  DAG Structure:")
    print("    [research] → [codegen] → [review]  → [deploy]")
    print("                             → [testing] ↗")
    print()

    # Execute
    results = await workflow.run()

    # Report
    print(f"\n  Workflow Status: {workflow.status.value}")
    print(f"  Node Results:")
    for node_id, node_result in results.items():
        elapsed = f"{node_result.elapsed:.3f}s" if node_result.elapsed else "N/A"
        status = "✓" if node_result.error is None else "✗"
        print(f"    {status} {node_id:12s} ({elapsed})")

    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║    SwarmAgent — Multi-Agent Workflow Demonstration      ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # Reset shared state
    pipeline_state.clear()
    pipeline_state.update({"context": None, "code": None, "review": None, "tests": None, "deployed": False})

    # Run manual workflow (more control over DAG structure)
    await run_manual_workflow()

    # Reset for orchestrated mode
    pipeline_state.clear()
    pipeline_state.update({"context": None, "code": None, "review": None, "tests": None, "deployed": False})

    # Run orchestrated mode (automatic planning)
    await run_with_orchestrator()

    print("\n" + "=" * 60)
    print("Done! Both workflow modes completed successfully.")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())
