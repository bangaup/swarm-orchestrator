# Architecture

This document describes the internal architecture of SwarmAgent, the design patterns used, data flows, and extension points.

## System Overview

SwarmAgent is a multi-agent orchestration framework built on `asyncio`. It follows a layered architecture with clear separation of concerns:

```
┌──────────────────────────────────────────────────────────────┐
│                    APPLICATION LAYER                          │
│   User code creates orchestrators, registers agents,         │
│   submits goals.                                             │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│                    ORCHESTRATION LAYER                        │
│   SwarmOrchestrator → PlannerAgent → WorkflowEngine          │
│   Goal decomposition, task distribution, result collection   │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│                      AGENT LAYER                             │
│   BaseAgent (abstract) → CoderAgent, ResearcherAgent, etc.   │
│   plan() → execute() → reflect() → communicate()            │
└──────────────────────┬───────────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────────┐
│                   INFRASTRUCTURE LAYER                        │
│   MessageBus · SharedMemoryStore · AgentRegistry · Providers │
│   Cross-cutting: logging, metrics, config, exceptions        │
└──────────────────────────────────────────────────────────────┘
```

## Component Diagram

### Core Layer (`src/core/`)

```
┌─────────────────────────────────────────────────────┐
│                   BaseAgent (ABC)                     │
│                                                      │
│  Properties:                                         │
│    agent_id · agent_type · capabilities · lifecycle  │
│    metrics · state                                   │
│                                                      │
│  Lifecycle:                                          │
│    __init__ → startup() → run() → shutdown()         │
│                                                      │
│  Abstract Methods:                                   │
│    plan(task) → list[dict]                           │
│    execute(task) → TaskResult                        │
│    reflect(result) → dict                            │
│    communicate(message) → Message | None             │
│                                                      │
│  Helpers:                                            │
│    execute_with_metrics(task) → TaskResult           │
│    snapshot() → dict                                 │
└─────────────────────────────────────────────────────┘
          │
          │ subclasses
          ▼
┌──────────────┬──────────────┬──────────────┬──────────────┐
│  CoderAgent  │ResearcherAgent│ ReviewerAgent│ ExecutorAgent│
│  (code gen)  │(web research) │(code review) │(task exec)   │
└──────────────┴──────────────┴──────────────┴──────────────┘
```

**State Models** (Pydantic):
- `AgentState[T]` — Full observable state, generic over domain context
- `AgentMetrics` — Performance counters (tasks completed/failed, execution times, heartbeat)
- `AgentLifecycle` — Enum: INITIALIZING → READY → RUNNING → STOPPING → STOPPED / ERROR
- `TaskDefinition` — A unit of work with priority, dependencies, timeout, retry config
- `TaskResult` — Standardised result envelope with success flag, output, timing
- `AgentMessage` — Inter-agent message with type, sender, receiver, correlation ID

### Orchestration Layer (`src/orchestration/`)

```
SwarmOrchestrator
  │
  ├─ PlannerAgent ──── Decomposes goals into ExecutionPlan
  │     │                containing SubTasks with dependencies
  │     └─ PlanningStrategy (pluggable)
  │
  ├─ TaskDistributionStrategy ──── Selects agent for each subtask
  │     ├─ RoundRobinStrategy
  │     ├─ LeastLoadedStrategy (default)
  │     └─ PriorityAffinityStrategy
  │
  ├─ RetryPolicy ──── Max retries, backoff config
  ├─ FallbackPolicy ──── Try next-best agent on failure
  │
  └─ OrchestratorObserver ──── Lifecycle hooks
        └─ DefaultOrchestratorObserver (logging)
```

**Execution flow:**
1. `orchestrate(goal)` receives a natural-language goal
2. `PlannerAgent.create_plan()` decomposes it into `SubTask` objects
3. `WorkflowBuilder` constructs a DAG from the plan
4. For each subtask, a distributed handler wraps agent selection + retry + fallback
5. `WorkflowInstance.run()` executes the DAG respecting dependencies
6. Results are collected into `OrchestrationResult`

### Workflow Engine (`src/orchestration/workflow_engine.py`)

```
WorkflowBuilder (Builder Pattern)
  │
  ├─ add_node(id, handler, deps, ...)
  ├─ depends_on(node_id, *deps)
  ├─ with_strategy(ExecutionStrategy)
  ├─ with_observer(WorkflowObserver)
  ├─ with_checkpoints(CheckpointStore)
  │
  └─ build() → WorkflowInstance
                    │
                    ├─ run()        → Dict[str, NodeResult]
                    ├─ cancel()
                    ├─ pause() / resume()
                    ├─ rollback()
                    └─ restore_from_checkpoint()
```

**Node lifecycle:**
```
PENDING → QUEUED → RUNNING → SUCCESS
                           → FAILED → (retry) → RUNNING
                                     → (exhausted) → FAILED
                                     → dependents SKIPPED
```

### Communication Layer (`src/communication/`)

```
MessageBus
  │
  ├─ subscribe(topic_pattern, handler, filters, ...)
  │     Topics: "task.coder.completed"
  │     Wildcards: "*" (single segment), "**" (any depth)
  │     Filters: list of predicates on AgentMessage
  │
  ├─ publish(topic, message) → accepted_count
  ├─ publish_many([(topic, msg), ...])
  │
  ├─ Retry Queues (per-subscriber)
  │     Failed deliveries → retry with backoff → dead letter
  │
  └─ Dead Letter Queue (bounded, inspectable)
```

### Memory Layer (`src/memory/`)

```
SharedMemoryStore
  │
  ├─ Namespaces: isolated key spaces (e.g. per agent)
  ├─ CRUD: set(), get(), delete(), has(), keys(), clear()
  ├─ TTL: per-key expiry with lazy + background GC
  └─ Pub/Sub: subscribe("*", callback) for change notifications
        ChangeEvent: namespace, key, action (SET|DELETE|EXPIRED)
```

### Registry Layer (`src/core/agent_registry.py`)

```
AgentRegistry
  │
  ├─ register(agent) / unregister(agent_id)
  ├─ get(agent_id) → BaseAgent
  ├─ list_agents(type=, lifecycle=) → list[BaseAgent]
  ├─ find_by_capability(cap) → list[BaseAgent]
  ├─ find_best_match(required_caps, prefer_type=) → BaseAgent | None
  │
  ├─ Health Checks (background loop)
  │     check_health(agent_id) → bool
  │     Auto-evict after N consecutive failures
  │
  └─ Event Hooks
        add_hook(callback)  — fired on register/unregister/evict
```

## Data Flow

### Typical Orchestration

```
User                  Orchestrator          Planner        WorkflowEngine      Agents
  │                        │                   │                 │                │
  │  orchestrate("goal")   │                   │                 │                │
  │──────────────────────▶│                   │                 │                │
  │                        │  create_plan()    │                 │                │
  │                        │─────────────────▶│                 │                │
  │                        │  ExecutionPlan    │                 │                │
  │                        │◀─────────────────│                 │                │
  │                        │                   │                 │                │
  │                        │  build_workflow()  │                 │                │
  │                        │──────────────────────────────────▶│                │
  │                        │                   │                 │                │
  │                        │                   │                 │  run(node_A)   │
  │                        │                   │                 │──────────────▶│
  │                        │                   │                 │  NodeResult    │
  │                        │                   │                 │◀──────────────│
  │                        │                   │                 │                │
  │                        │                   │                 │  run(node_B)   │
  │                        │                   │                 │──────────────▶│
  │                        │                   │                 │  ...           │
  │                        │                   │                 │                │
  │  OrchestrationResult   │                   │                 │                │
  │◀──────────────────────│                   │                 │                │
```

### Message Bus Flow

```
Publisher              MessageBus           Subscriber A       Subscriber B
  │                        │                    │                    │
  │ publish("task.X", msg) │                    │                    │
  │───────────────────────▶│                    │                    │
  │                        │  match patterns    │                    │
  │                        │  apply filters     │                    │
  │                        │───────────────────▶│                    │
  │                        │  handler(msg)      │                    │
  │                        │◀───────────────────│                    │
  │                        │                    │                    │
  │                        │  match patterns    │                    │
  │                        │  apply filters     │                    │
  │                        │───────────────────────────────────────▶│
  │                        │  handler(msg)      │                    │
  │                        │◀───────────────────────────────────────│
  │                        │                    │                    │
  │                        │  [if handler fails → retry queue]      │
  │                        │  [if retries exhausted → dead letter]  │
```

## Design Patterns

| Pattern | Where Used | Purpose |
|---------|-----------|---------|
| **Strategy** | `TaskDistributionStrategy`, `ExecutionStrategy` | Pluggable algorithms for agent selection and node scheduling |
| **Observer** | `OrchestratorObserver`, `WorkflowObserver` | Lifecycle hooks without coupling |
| **Builder** | `WorkflowBuilder` | Fluent DAG construction with validation |
| **Template Method** | `BaseAgent` lifecycle | Fixed lifecycle skeleton with overridable hooks |
| **Abstract Factory** | `BaseProvider` | Uniform interface across LLM backends |
| **Registry** | `AgentRegistry` | Centralised agent discovery and health management |
| **Pub/Sub** | `MessageBus` | Decoupled inter-agent communication |
| **Mediator** | `SwarmOrchestrator` | Coordinates agents without direct coupling |

## Extension Points

### 1. Custom Agents
Subclass `BaseAgent` and implement the four abstract methods:
```python
class MyAgent(BaseAgent):
    async def plan(self, task): ...
    async def execute(self, task): ...
    async def reflect(self, result): ...
    async def communicate(self, message): ...
```

### 2. Custom Task Distribution
Implement `TaskDistributionStrategy`:
```python
class CostOptimisedStrategy(TaskDistributionStrategy):
    def select_agent(self, subtask, agents):
        # Custom logic considering cost, latency, reliability
        ...
```

### 3. Custom Workflow Observers
Implement `WorkflowObserver` or `OrchestratorObserver` for metrics, tracing, alerting:
```python
class PrometheusObserver(OrchestratorObserver):
    async def on_subtask_complete(self, orch_id, subtask, result):
        PROM_HISTOGRAM.labels(task=subtask.name).observe(result.elapsed)
```

### 4. Custom Execution Strategies
Implement `ExecutionStrategy` for specialised scheduling:
```python
class PriorityStrategy(ExecutionStrategy):
    async def execute_nodes(self, nodes, executor):
        sorted_nodes = sorted(nodes, key=lambda n: n.metadata.get("priority", 0))
        for node in sorted_nodes:
            await executor(node)
```

### 5. Custom LLM Providers
Subclass `BaseProvider`:
```python
class MyLLMProvider(BaseProvider):
    async def complete(self, prompt, **kwargs): ...
    async def stream(self, prompt, **kwargs): ...
```

### 6. Custom Planners
Subclass `PlannerAgent` to change how goals are decomposed:
```python
class ChainOfThoughtPlanner(PlannerAgent):
    async def create_plan(self, goal, context, available_handlers):
        # Multi-step reasoning before producing subtasks
        ...
```

## Thread Safety & Concurrency

- All public APIs are `async`-native
- Internal state is protected by `asyncio.Lock` (not `threading.Lock`)
- The `MessageBus` uses per-subscriber retry queues with dedicated background tasks
- `SharedMemoryStore` publishes change events outside the lock to avoid deadlocks
- `AgentRegistry` health checks run as a single background task, not per-agent

## Error Handling Strategy

1. **Agent-level**: `execute_with_metrics()` catches exceptions, records metrics, returns `TaskResult(success=False)`
2. **Workflow-level**: Failed nodes trigger retry (configurable), then skip dependents
3. **Orchestrator-level**: `RetryPolicy` + `FallbackPolicy` provide multi-agent resilience
4. **Message-level**: Failed deliveries retry with backoff; exhausted messages go to DLQ
5. **Registry-level**: Agents that fail health checks N times are auto-evicted
