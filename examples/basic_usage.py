#!/usr/bin/env python3
"""
Basic Usage Example
===================

Demonstrates the simplest way to use SwarmAgent:

1. Create an orchestrator
2. Register agents with capabilities
3. Submit a goal and collect results

Run:
    python examples/basic_usage.py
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
    RetryPolicy,
    FallbackPolicy,
)


# ---------------------------------------------------------------------------
# Define agent handler functions
# ---------------------------------------------------------------------------


async def code_generator(subtask, **kwargs):
    """Simulate a code-generation agent."""
    spec = subtask.metadata.get("spec", "hello world")
    print(f"  [CoderAgent] Generating code for: {spec}")
    await asyncio.sleep(0.1)  # Simulate work
    return {
        "code": f'print("Hello from SwarmAgent!")',
        "language": "python",
        "lines": 1,
    }


async def code_reviewer(subtask, **kwargs):
    """Simulate a code-review agent."""
    print(f"  [ReviewerAgent] Reviewing code...")
    await asyncio.sleep(0.1)
    return {
        "verdict": "approve",
        "comments": ["Code looks clean", "No issues found"],
        "score": 9.5,
    }


async def test_runner(subtask, **kwargs):
    """Simulate a test-execution agent."""
    print(f"  [TestRunner] Running tests...")
    await asyncio.sleep(0.1)
    return {
        "tests_passed": 12,
        "tests_failed": 0,
        "coverage": 94.5,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main():
    print("=" * 60)
    print("SwarmAgent — Basic Usage Example")
    print("=" * 60)

    # 1. Create the orchestrator
    orchestrator = SwarmOrchestrator(
        retry_policy=RetryPolicy(max_retries=2, backoff_base=0.5),
        fallback_policy=FallbackPolicy(enabled=True),
    )

    # 2. Register agents with their capabilities
    coder_id = orchestrator.register_agent(
        name="coder",
        invoke=code_generator,
        capability=AgentCapability(
            handler_names={"code_generation", "refactoring"},
            max_concurrency=2,
        ),
    )
    print(f"Registered coder agent: {coder_id}")

    reviewer_id = orchestrator.register_agent(
        name="reviewer",
        invoke=code_reviewer,
        capability=AgentCapability(
            handler_names={"code_review", "quality_check"},
            max_concurrency=1,
        ),
    )
    print(f"Registered reviewer agent: {reviewer_id}")

    tester_id = orchestrator.register_agent(
        name="tester",
        invoke=test_runner,
        capability=AgentCapability(
            handler_names={"test_execution", "coverage_analysis"},
            max_concurrency=3,
        ),
    )
    print(f"Registered tester agent: {tester_id}")

    print(f"\nTotal agents: {len(orchestrator.agents)}")
    print(f"Available:    {len(orchestrator.available_agents)}")

    # 3. Submit a goal
    print(f"\n{'─' * 60}")
    print("Submitting goal: 'Generate a Python hello-world script'")
    print(f"{'─' * 60}\n")

    result = await orchestrator.orchestrate(
        goal="Generate a Python hello-world script",
        context={"language": "python", "style": "minimal"},
    )

    # 4. Print results
    print(f"\n{'=' * 60}")
    print(f"Orchestration Result")
    print(f"{'=' * 60}")
    print(f"  ID:       {result.orchestration_id}")
    print(f"  Status:   {result.workflow_status.value}")
    print(f"  Success:  {result.success}")
    print(f"  Elapsed:  {result.elapsed:.3f}s")
    print(f"  Plan:     {len(result.plan.subtasks)} subtask(s)")

    if result.node_results:
        print(f"\n  Node Results:")
        for node_id, node_result in result.node_results.items():
            status = "✓" if node_result.error is None else "✗"
            elapsed = f"{node_result.elapsed:.3f}s" if node_result.elapsed else "N/A"
            print(f"    {status} {node_id} ({elapsed})")
            if node_result.output:
                for key, value in node_result.output.items():
                    print(f"       {key}: {value}")

    if result.error:
        print(f"\n  Error: {result.error}")

    print()


if __name__ == "__main__":
    asyncio.run(main())
