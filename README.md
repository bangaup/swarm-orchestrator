<p align="center">
  <img src="https://img.shields.io/badge/version-0.1.0-blue" alt="version"/>
  <img src="https://img.shields.io/badge/python-3.11+-green" alt="python"/>
  <img src="https://img.shields.io/badge/license-MIT-brightgreen" alt="license"/>
  <img src="https://img.shields.io/badge/asyncio-native-orange" alt="asyncio"/>
  <img src="https://img.shields.io/badge/tests-passing-brightgreen" alt="tests"/>
</p>

# 🐝 SwarmAgent — Multi-Agent AI Orchestration System

A production-grade, asyncio-native framework for building, orchestrating, and scaling teams of autonomous AI agents. SwarmAgent lets you decompose complex goals into subtasks, distribute them across heterogeneous agents, and collect results — with built-in retry, checkpointing, rollback, and observability.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      SwarmOrchestrator                          │
│  ┌────────────┐  ┌──────────────────┐  ┌─────────────────────┐ │
│  │ Planner    │  │ TaskDistribution │  │  Retry / Fallback   │ │
│  │ Agent      │──│ Strategy         │──│  Policies            │ │
│  └────────────┘  └──────────────────┘  └─────────────────────┘ │
│         │                │                        │             │
│         ▼                ▼                        ▼             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                   WorkflowEngine (DAG)                    │  │
│  │  ┌─────────┐   ┌─────────┐   ┌─────────┐   ┌─────────┐ │  │
│  │  │ Node A  │──▶│ Node B  │──▶│ Node C  │   │ Node D  │ │  │
│  │  └─────────┘   └─────────┘   └─────────┘   └─────────┘ │  │
│  │       │                              ▲           │       │  │
│  │       └──────────────────────────────┘           │       │  │
│  └──────────────────────────────────────────────────────────┘  │
│         │                │                        │             │
│         ▼                ▼                        ▼             │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │                     Agent Layer                           │  │
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐ │  │
│  │  │  Coder   │  │Researcher│  │ Reviewer │  │ Executor │ │  │
│  │  │  Agent   │  │  Agent   │  │  Agent   │  │  Agent   │ │  │
│  │  └──────────┘  └──────────┘  └──────────┘  └──────────┘ │  │
│  └──────────────────────────────────────────────────────────┘  │
│         │                │                        │             │
│         ▼                ▼                        ▼             │
│  ┌────────────┐  ┌──────────────┐  ┌────────────────────────┐  │
│  │  Message   │  │   Shared     │  │   Agent Registry       │  │
│  │  Bus       │  │   Memory     │  │   (Health Checks)      │  │
│  └────────────┘  └──────────────┘  └────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## ✨ Features

- **Pluggable Agent Architecture** — Abstract `BaseAgent` with four extension points: `plan`, `execute`, `reflect`, `communicate`
- **DAG Workflow Engine** — Build complex dependency graphs with parallel/sequential execution, retries, timeouts, and rollback
- **Intelligent Task Distribution** — Pluggable strategies: RoundRobin, LeastLoaded, PriorityAffinity
- **Async Message Bus** — Topic-based pub/sub with wildcard routing (`*`, `**`), per-subscriber filtering, retry queues, and dead-letter queue
- **Shared Memory Store** — Namespaced key-value store with TTL, automatic expiry, and change notifications
- **Agent Registry** — Centralised discovery, capability-based matching, background health checks with auto-eviction
- **Checkpoint & Resume** — Persist workflow state to disk; resume after crash or manual restart
- **Observability** — Built-in metrics, heartbeat monitoring, structured logging, and observer hooks at every layer
- **Provider Abstraction** — Swap LLM backends (OpenAI, Anthropic, Ollama) via a unified `BaseProvider` interface
- **100% Async** — Native `asyncio` from the ground up; no blocking calls in the hot path

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/nousresearch/swarm-agent.git
cd swarm-agent
pip install -e ".[dev]"
```

### Minimal Example

```python
import asyncio
from src.orchestration.swarm_orchestrator import (
    SwarmOrchestrator,
    AgentCapability,
)

async def my_coder(subtask, **kwargs):
    return {"code": "print('Hello, Swarm!')", "language": "python"}

async def main():
    orch = SwarmOrchestrator()

    orch.register_agent(
        name="coder",
        invoke=my_coder,
        capability=AgentCapability(
            handler_names={"code_generation", "refactoring"},
            max_concurrency=2,
        ),
    )

    result = await orch.orchestrate("Write a hello-world script in Python")

    print(f"Status:  {result.workflow_status}")
    print(f"Elapsed: {result.elapsed:.2f}s")
    for nid, nr in result.node_results.items():
        print(f"  Node {nid}: {nr.output}")

asyncio.run(main())
```

### Running the Examples

```bash
python examples/basic_usage.py
python examples/multi_agent_workflow.py
```

## 📖 API Overview

| Layer | Key Classes | Purpose |
|-------|------------|---------|
| **Core** | `BaseAgent`, `AgentState`, `TaskDefinition`, `TaskResult` | Agent abstraction & state models |
| **Agents** | `CoderAgent`, `ResearcherAgent`, `ReviewerAgent`, `ExecutorAgent` | Concrete agent implementations |
| **Orchestration** | `SwarmOrchestrator`, `PlannerAgent`, `ExecutionPlan` | Goal → plan → execution |
| **Workflow** | `WorkflowBuilder`, `WorkflowInstance`, `WorkflowNode` | DAG construction & runtime |
| **Communication** | `MessageBus`, `AgentMessage` | Pub/sub messaging |
| **Memory** | `SharedMemoryStore`, `StateStore` | Shared state & persistence |
| **Registry** | `AgentRegistry` | Discovery & health management |
| **Providers** | `BaseProvider`, `OpenAIProvider`, `AnthropicProvider`, `OllamaProvider` | LLM backend abstraction |
| **Monitoring** | `MetricsCollector`, `Dashboard` | Observability & metrics |

For the full API reference see **[docs/API.md](docs/API.md)**.

## 📂 Project Structure

```
swarm-agent/
├── src/
│   ├── core/               # Base abstractions & state models
│   │   ├── base_agent.py
│   │   ├── agent_state.py
│   │   ├── agent_registry.py
│   │   └── task_queue.py
│   ├── agents/             # Concrete agent implementations
│   │   ├── coder_agent.py
│   │   ├── researcher_agent.py
│   │   ├── reviewer_agent.py
│   │   └── executor_agent.py
│   ├── orchestration/      # Planning & execution engine
│   │   ├── swarm_orchestrator.py
│   │   ├── workflow_engine.py
│   │   └── planner_agent.py
│   ├── communication/      # Messaging infrastructure
│   │   ├── message_bus.py
│   │   └── agent_protocol.py
│   ├── memory/             # Shared state stores
│   │   ├── shared_memory.py
│   │   └── state_store.py
│   ├── providers/          # LLM provider abstraction
│   │   ├── base_provider.py
│   │   ├── openai_provider.py
│   │   ├── anthropic_provider.py
│   │   └── ollama_provider.py
│   ├── monitoring/         # Observability
│   │   ├── metrics.py
│   │   └── dashboard.py
│   └── utils/              # Config, logging, exceptions
│       ├── config.py
│       ├── logging.py
│       └── exceptions.py
├── examples/
│   ├── basic_usage.py
│   └── multi_agent_workflow.py
├── docs/
│   ├── ARCHITECTURE.md
│   └── API.md
├── tests/
├── pyproject.toml
└── README.md
```

## 🔧 Advanced Usage

### Custom Agent

```python
from src.core.base_agent import BaseAgent
from src.core.agent_state import TaskDefinition, TaskResult, AgentMessage

class MyAgent(BaseAgent):
    def __init__(self):
        super().__init__(agent_type="custom", capabilities=["my_skill"])

    async def plan(self, task):
        return [{"type": "step_1", "description": "Do something"}]

    async def execute(self, task):
        result = await self.execute_with_metrics(task)
        return result

    async def reflect(self, result):
        return {"lessons": ["Task completed successfully"]}

    async def communicate(self, message):
        return None  # No reply needed
```

### Workflow with Dependencies

```python
from src.orchestration.workflow_engine import WorkflowBuilder, ParallelStrategy

builder = WorkflowBuilder("my-workflow")
builder.with_strategy(ParallelStrategy(max_concurrency=4))

builder.add_node("fetch",    name="Fetch Data",    handler=fetch_handler)
builder.add_node("process",  name="Process Data",  handler=process_handler,
                dependencies={"fetch"})
builder.add_node("validate", name="Validate",      handler=validate_handler,
                dependencies={"process"})
builder.add_node("store",    name="Store Results",  handler=store_handler,
                dependencies={"validate"})

workflow = builder.build()
results = await workflow.run()
```

### Custom Task Distribution

```python
from src.orchestration.swarm_orchestrator import (
    TaskDistributionStrategy, SwarmOrchestrator
)

class MyStrategy(TaskDistributionStrategy):
    def select_agent(self, subtask, agents):
        # Your custom selection logic
        candidates = [a for a in agents if a.available]
        return candidates[0] if candidates else None

orch = SwarmOrchestrator(distribution_strategy=MyStrategy())
```

## 🤝 Contributing

Contributions are welcome! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch: `git checkout -b feature/my-feature`
3. **Install** dev dependencies: `pip install -e ".[dev]"`
4. **Make** your changes with tests
5. **Run** the test suite: `pytest tests/ -v`
6. **Submit** a pull request

### Development Setup

```bash
# Install with dev extras
pip install -e ".[dev]"

# Run tests
pytest tests/ -v --cov=src

# Type checking
mypy src/

# Linting
ruff check src/
```

### Guidelines

- All new agents must subclass `BaseAgent` and implement `plan`, `execute`, `reflect`, `communicate`
- Add unit tests for new functionality
- Follow the existing code style (type hints, docstrings, `__future__` annotations)
- Keep public APIs backward-compatible; deprecate before removing

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

## 🙏 Acknowledgements

Built by [Nous Research](https://nousresearch.com). Powered by the Hermes model family.
