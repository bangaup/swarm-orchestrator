# API Reference

Complete reference for all public classes, methods, and type definitions in SwarmAgent.

---

## Core (`src.core`)

### `BaseAgent`

Abstract base class for all agents. Subclasses must implement `plan`, `execute`, `reflect`, `communicate`.

```python
class BaseAgent(ABC):
    def __init__(
        self,
        agent_type: str = "base",
        agent_id: str | None = None,
        capabilities: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        heartbeat_interval_s: float = 10.0,
    ) -> None: ...
```

**Properties:**

| Property | Type | Description |
|----------|------|-------------|
| `agent_id` | `str` | Unique identifier (auto-generated UUID if not provided) |
| `agent_type` | `str` | Semantic type (e.g. `"coder"`, `"researcher"`) |
| `state` | `AgentState` | Full observable state snapshot |
| `metrics` | `AgentMetrics` | Performance counters |
| `lifecycle` | `AgentLifecycle` | Current lifecycle stage |
| `capabilities` | `list[str]` | Capability tags for discovery |

**Lifecycle Methods:**

```python
async def startup(self) -> None
```
Async initialisation hook. Override to allocate resources. Transitions to `INITIALIZING`.

```python
async def run(self) -> None
```
Start heartbeat and enter main event loop. Transitions: `READY` → `RUNNING`. Blocks until `shutdown()` is called.

```python
async def shutdown(self) -> None
```
Signal graceful stop. Transitions to `STOPPING` → `STOPPED`.

**Abstract Methods (must implement):**

```python
async def plan(self, task: TaskDefinition) -> list[dict[str, Any]]
```
Produce an execution plan for the given task. Returns a list of step dicts, each with at least a `"type"` key.

```python
async def execute(self, task: TaskDefinition) -> TaskResult
```
Execute a task and return a `TaskResult`. Use `execute_with_metrics()` wrapper for automatic timing/error handling.

```python
async def reflect(self, result: TaskResult) -> dict[str, Any]
```
Inspect execution result and produce reflection insights for self-improvement.

```python
async def communicate(self, message: AgentMessage) -> AgentMessage | None
```
Handle an inbound message. Return a reply message, or `None` if no reply needed.

**Helpers:**

```python
async def execute_with_metrics(self, task: TaskDefinition) -> TaskResult
```
Wraps `execute()` with timing, error handling, and metrics recording. Recommended for all concrete agents.

```python
def snapshot(self) -> dict[str, Any]
```
Return a JSON-safe snapshot of the agent's full state.

**Example:**
```python
class MyAgent(BaseAgent):
    def __init__(self):
        super().__init__(agent_type="custom", capabilities=["analysis"])

    async def plan(self, task):
        return [{"type": "analyse", "description": "Run analysis"}]

    async def execute(self, task):
        return await self.execute_with_metrics(task)

    async def reflect(self, result):
        return {"success": result.success}

    async def communicate(self, message):
        return None
```

---

### `AgentState`

Pydantic model for full agent state. Generic over `T` for domain-specific context.

```python
class AgentState(BaseModel, Generic[T]):
    agent_id: str
    agent_type: str
    lifecycle: AgentLifecycle
    capabilities: list[str]
    metadata: dict[str, Any]
    metrics: AgentMetrics
    current_task_id: str | None
    created_at: datetime
    updated_at: datetime
    context: T | None

    def touch(self) -> None  # Update updated_at to now
```

---

### `AgentLifecycle`

```python
class AgentLifecycle(str, Enum):
    INITIALIZING = "initializing"
    READY = "ready"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
```

---

### `AgentMetrics`

```python
class AgentMetrics(BaseModel):
    tasks_completed: int = 0
    tasks_failed: int = 0
    tasks_cancelled: int = 0
    total_execution_time_s: float = 0.0
    average_execution_time_s: float = 0.0
    last_heartbeat: datetime | None = None
    error_count: int = 0
    last_error: str | None = None
    uptime_s: float = 0.0
    custom: dict[str, Any]

    def record_success(self, execution_time_s: float) -> None
    def record_failure(self, error: str) -> None
    def heartbeat(self) -> None
```

---

### `TaskDefinition`

```python
class TaskDefinition(BaseModel):
    task_id: str
    task_type: str
    payload: dict[str, Any]
    priority: TaskPriority
    status: TaskStatus
    assigned_agent_id: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    deadline: datetime | None
    timeout_s: float = 300.0
    max_retries: int = 3
    retry_count: int = 0
    result: dict[str, Any] | None
    error: str | None
    depends_on: list[str]
    tags: list[str]
    metadata: dict[str, Any]

    @property
    def is_terminal(self) -> bool
    @property
    def can_retry(self) -> bool
```

---

### `TaskResult`

```python
class TaskResult(BaseModel):
    task_id: str
    agent_id: str
    success: bool
    output: dict[str, Any]
    error: str | None
    execution_time_s: float = 0.0
    metadata: dict[str, Any]
    timestamp: datetime
```

---

### `AgentMessage`

```python
class AgentMessage(BaseModel):
    message_id: str
    message_type: MessageType
    sender_id: str
    receiver_id: str | None  # None = broadcast
    subject: str = ""
    body: dict[str, Any]
    correlation_id: str | None
    reply_to: str | None
    timestamp: datetime
    ttl_s: float | None
    metadata: dict[str, Any]
```

---

### `TaskPriority`

```python
class TaskPriority(int, Enum):
    CRITICAL = 0
    HIGH = 1
    NORMAL = 2
    LOW = 3
    BACKGROUND = 4
```

---

### `MessageType`

```python
class MessageType(str, Enum):
    COMMAND = "command"
    QUERY = "query"
    RESPONSE = "response"
    EVENT = "event"
    HEARTBEAT = "heartbeat"
    ERROR = "error"
    BROADCAST = "broadcast"
```

---

### `AgentRegistry`

Central registry for agent discovery and health management.

```python
class AgentRegistry:
    def __init__(
        self,
        health_check_interval_s: float = 30.0,
        unhealthy_threshold: int = 3,
        default_health_check: HealthCheckFn | None = None,
    ) -> None
```

**Lifecycle:**
```python
async def start(self) -> None   # Start background health checks
async def stop(self) -> None    # Stop health checks
```

**Registration:**
```python
async def register(self, agent: BaseAgent) -> None
async def unregister(self, agent_id: str) -> None  # Raises AgentNotFoundError
```

**Discovery:**
```python
async def get(self, agent_id: str) -> BaseAgent  # Raises AgentNotFoundError
async def list_agents(
    self, *, agent_type: str | None = None, lifecycle: AgentLifecycle | None = None
) -> list[BaseAgent]
async def find_by_capability(self, capability: str) -> list[BaseAgent]
async def find_best_match(
    self, required_capabilities: list[str], *, prefer_type: str | None = None
) -> BaseAgent | None
```

**Health:**
```python
async def check_health(self, agent_id: str) -> bool
```

**Hooks:**
```python
def add_hook(self, hook: Callable[[str, str, AgentState | None], Coroutine]) -> None
```

**Introspection:**
```python
@property
def count(self) -> int
def snapshot(self) -> list[dict[str, Any]]
```

**Example:**
```python
registry = AgentRegistry(health_check_interval_s=15.0)
await registry.start()
await registry.register(my_agent)
agents = await registry.find_by_capability("code_generation")
best = await registry.find_best_match(["code_generation", "testing"])
await registry.stop()
```

---

## Orchestration (`src.orchestration`)

### `SwarmOrchestrator`

Main entry point for multi-agent orchestration.

```python
class SwarmOrchestrator:
    def __init__(
        self,
        planner: PlannerAgent | None = None,
        distribution_strategy: TaskDistributionStrategy | None = None,
        retry_policy: RetryPolicy | None = None,
        fallback_policy: FallbackPolicy | None = None,
        observer: OrchestratorObserver | None = None,
        checkpoint_store: CheckpointStore | None = None,
        max_concurrency: int = 0,
    ) -> None
```

**Agent Management:**
```python
def register_agent(
    self,
    name: str,
    invoke: Callable[..., Awaitable[Any]],
    capability: AgentCapability,
    agent_id: str | None = None,
) -> str  # Returns agent ID

def unregister_agent(self, agent_id: str) -> None
def get_agent(self, agent_id: str) -> AgentHandle

@property
def agents(self) -> list[AgentHandle]
@property
def available_agents(self) -> list[AgentHandle]
```

**Orchestration:**
```python
async def orchestrate(
    self, goal: str, context: dict[str, Any] | None = None
) -> OrchestrationResult

async def orchestrate_plan(self, plan: ExecutionPlan) -> OrchestrationResult
```

**Example:**
```python
orch = SwarmOrchestrator(
    retry_policy=RetryPolicy(max_retries=3, backoff_base=0.5),
    fallback_policy=FallbackPolicy(enabled=True),
    max_concurrency=4,
)
orch.register_agent("coder", coder_fn, AgentCapability(handler_names={"code_gen"}))
result = await orch.orchestrate("Build a REST API")
```

---

### `AgentCapability`

```python
@dataclass
class AgentCapability:
    handler_names: set[str]
    max_concurrency: int = 1
    tags: set[str] = field(default_factory=set)
    metadata: dict[str, Any] = field(default_factory=dict)
```

---

### `OrchestrationResult`

```python
@dataclass
class OrchestrationResult:
    orchestration_id: str
    goal: str
    plan: ExecutionPlan
    workflow_status: WorkflowStatus
    node_results: dict[str, NodeResult]
    started_at: datetime
    finished_at: datetime | None
    error: BaseException | None

    @property
    def elapsed(self) -> float | None
    @property
    def success(self) -> bool
```

---

### `TaskDistributionStrategy`

```python
class TaskDistributionStrategy(ABC):
    @abstractmethod
    def select_agent(
        self, subtask: SubTask, agents: list[AgentHandle]
    ) -> AgentHandle | None
```

Built-in implementations:
- `RoundRobinStrategy` — Cycles through available agents
- `LeastLoadedStrategy` — Prefers agent with lowest current load (default)
- `PriorityAffinityStrategy` — Matches agent tags to subtask priority

---

### `RetryPolicy`

```python
@dataclass
class RetryPolicy:
    max_retries: int = 2
    backoff_base: float = 1.0
    backoff_multiplier: float = 2.0
    retryable_exceptions: tuple = (Exception,)

    def delay(self, attempt: int) -> float
    def should_retry(self, attempt: int, error: BaseException) -> bool
```

---

### `FallbackPolicy`

```python
@dataclass
class FallbackPolicy:
    enabled: bool = True
    max_fallback_attempts: int = 2
```

---

### `OrchestratorObserver`

```python
class OrchestratorObserver(ABC):
    async def on_orchestration_start(self, orch_id: str, goal: str) -> None
    async def on_plan_created(self, orch_id: str, plan: ExecutionPlan) -> None
    async def on_subtask_assigned(self, orch_id: str, subtask: SubTask, agent_id: str) -> None
    async def on_subtask_complete(self, orch_id: str, subtask: SubTask, result: Any) -> None
    async def on_subtask_failed(self, orch_id: str, subtask: SubTask, error: BaseException) -> None
    async def on_orchestration_end(self, orch_id: str, result: OrchestrationResult) -> None
```

---

## Workflow Engine (`src.orchestration.workflow_engine`)

### `WorkflowBuilder`

Fluent builder for constructing DAG workflows.

```python
class WorkflowBuilder:
    def __init__(self, workflow_id: str | None = None) -> None
```

**Configuration:**
```python
def with_observer(self, observer: WorkflowObserver) -> WorkflowBuilder
def with_strategy(self, strategy: ExecutionStrategy) -> WorkflowBuilder
def with_checkpoints(
    self, store: CheckpointStore | None = None, auto: bool = True
) -> WorkflowBuilder
```

**Node Registration:**
```python
def add_node(
    self,
    node_id: str,
    name: str,
    handler: Callable[..., Awaitable[Any]],
    *,
    args: tuple = (),
    kwargs: dict | None = None,
    dependencies: set[str] | None = None,
    rollback: Callable[..., Awaitable[None]] | None = None,
    max_retries: int = 0,
    retry_delay: float = 1.0,
    timeout: float | None = None,
    metadata: dict | None = None,
) -> WorkflowBuilder

def depends_on(self, node_id: str, *dep_ids: str) -> WorkflowBuilder
```

**Build:**
```python
def build(self) -> WorkflowInstance  # Validates DAG (no cycles, all deps exist)
```

**Example:**
```python
workflow = (
    WorkflowBuilder("deploy-pipeline")
    .with_strategy(ParallelStrategy(max_concurrency=2))
    .with_checkpoints(CheckpointStore("/tmp/checkpoints"))
    .add_node("build", "Build", build_handler)
    .add_node("test", "Run Tests", test_handler, dependencies={"build"})
    .add_node("deploy", "Deploy", deploy_handler, dependencies={"test"},
              rollback=rollback_deploy, max_retries=2)
    .build()
)
```

---

### `WorkflowInstance`

Runtime representation of a workflow.

```python
class WorkflowInstance:
    @property
    def status(self) -> WorkflowStatus
    def get_node(self, node_id: str) -> WorkflowNode
    async def run(self) -> dict[str, NodeResult]
    async def cancel(self) -> None
    async def pause(self) -> None
    async def resume(self) -> None
    async def rollback(self) -> None
    async def restore_from_checkpoint(self, checkpoint: CheckpointData) -> set[str]
```

---

### `ExecutionStrategy`

```python
class ExecutionStrategy(ABC):
    @abstractmethod
    async def execute_nodes(
        self,
        nodes: list[WorkflowNode],
        executor: Callable[[WorkflowNode], Awaitable[None]],
    ) -> None
```

Built-in: `ParallelStrategy(max_concurrency=0)`, `SequentialStrategy`

---

### `WorkflowObserver`

```python
class WorkflowObserver(ABC):
    async def on_workflow_start(self, workflow_id: str) -> None
    async def on_workflow_end(self, workflow_id: str, status: WorkflowStatus) -> None
    async def on_node_start(self, workflow_id: str, node_id: str) -> None
    async def on_node_end(self, workflow_id: str, node_id: str, status: NodeStatus, result: NodeResult) -> None
    async def on_checkpoint(self, workflow_id: str, checkpoint: CheckpointData) -> None
```

---

### `CheckpointStore`

```python
class CheckpointStore:
    def __init__(self, directory: str | Path = "/tmp/swarm_checkpoints") -> None
    async def save(self, checkpoint: CheckpointData) -> Path
    async def load_latest(self, workflow_id: str) -> CheckpointData | None
```

---

### Enums

```python
class NodeStatus(Enum):
    PENDING | QUEUED | RUNNING | SUCCESS | FAILED | SKIPPED | CANCELLED | ROLLED_BACK

class WorkflowStatus(Enum):
    CREATED | RUNNING | PAUSED | SUCCESS | FAILED | CANCELLED | ROLLING_BACK | ROLLED_BACK
```

---

## Communication (`src.communication`)

### `MessageBus`

Async pub/sub with topic-based routing, wildcards, filtering, retry, and dead-letter queue.

```python
class MessageBus:
    def __init__(
        self,
        max_retries: int = 3,
        retry_delay_s: float = 1.0,
        dead_letter_capacity: int = 10_000,
    ) -> None
```

**Properties:**
```python
@property
def published_count(self) -> int
@property
def delivered_count(self) -> int
@property
def failed_count(self) -> int
@property
def dead_letters(self) -> list[DeadLetter]
```

**Subscription:**
```python
def subscribe(
    self,
    topic_pattern: str,
    handler: DeliveryHandler,
    *,
    subscriber_id: str | None = None,
    filters: list[MessageFilter] | None = None,
    max_retries: int | None = None,
    retry_delay_s: float | None = None,
) -> str  # Returns subscriber ID

def unsubscribe(self, subscriber_id: str) -> None
```

**Publishing:**
```python
async def publish(
    self, topic: str, message: AgentMessage, *, timeout_s: float | None = 30.0
) -> int  # Number of subscribers that accepted

async def publish_many(
    self, topic_messages: list[tuple[str, AgentMessage]], *, timeout_s: float | None = 30.0
) -> dict[str, int]
```

**Topic patterns:**
- `"task.coder.completed"` — exact match
- `"task.*.completed"` — `*` matches one segment
- `"task.**"` — `**` matches zero or more segments
- `"**"` — matches everything

**Example:**
```python
bus = MessageBus(max_retries=5)

async def on_task_event(msg: AgentMessage):
    print(f"Task event: {msg.subject}")

sub_id = bus.subscribe("task.*", on_task_event, subscriber_id="monitor")

msg = AgentMessage(
    message_type=MessageType.EVENT,
    sender_id="orchestrator",
    subject="task_completed",
    body={"task_id": "abc-123"},
)
await bus.publish("task.coder.completed", msg)
bus.unsubscribe(sub_id)
```

---

## Memory (`src.memory`)

### `SharedMemoryStore`

Namespaced key-value store with TTL and change notifications.

```python
class SharedMemoryStore:
    def __init__(self, gc_interval: float = 10.0) -> None
```

**Lifecycle:**
```python
async def start(self) -> None   # Start background GC
async def close(self) -> None   # Stop GC
```

**CRUD:**
```python
async def set(self, namespace: str, key: str, value: Any, ttl: float | None = None) -> None
async def get(self, namespace: str, key: str, default: Any | None = None) -> Any | None
async def delete(self, namespace: str, key: str) -> bool
async def has(self, namespace: str, key: str) -> bool
async def keys(self, namespace: str) -> list[str]
async def namespaces(self) -> list[str]
async def clear(self, namespace: str | None = None) -> None
```

**Pub/Sub:**
```python
async def subscribe(self, namespace: str, callback: SubscriberCallback) -> str
async def unsubscribe(self, sub_id: str) -> bool
```

**Example:**
```python
store = SharedMemoryStore()
await store.start()

await store.set("agent-1", "status", "running", ttl=60.0)
await store.set("agent-1", "last_task", {"id": "abc", "result": "success"})

status = await store.get("agent-1", "status")  # "running"
keys = await store.keys("agent-1")  # ["status", "last_task"]

# Subscribe to changes
async def on_change(event: ChangeEvent):
    print(f"{event.action}: {event.namespace}/{event.key}")

sub_id = await store.subscribe("agent-1", on_change)
await store.delete("agent-1", "status")  # Triggers callback
await store.unsubscribe(sub_id)
await store.close()
```

---

## Agents (`src.agents`)

### `CoderAgent`

Handles code generation, refactoring, testing, explanation, fixing, and optimisation.

```python
class CoderAgent(BaseAgent):
    def __init__(self, **kwargs) -> None
```

**Capabilities:** `code_generation`, `refactoring`, `test_generation`, `code_explanation`, `bug_fixing`, `performance_optimisation`, `multi_language`

**Task payload keys:**
- `task_type` (str, required) — `generate`, `refactor`, `test`, `explain`, `fix`, `optimise`
- `language` (str, required) — Target language
- `specification` (str, required) — Natural-language description or source code
- `context` (str, optional) — Additional context
- `test_framework` (str, optional) — Test framework preference

**Example:**
```python
agent = CoderAgent()
task = TaskDefinition(
    task_type="code_generation",
    payload={
        "task_type": "generate",
        "language": "python",
        "specification": "A function that reverses a string",
    },
)
result = await agent.execute(task)
print(result.output["code"])
```
