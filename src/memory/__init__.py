"""
Memory and state management layer for SwarmAgent.

This package provides two core facilities:

- :mod:`~swarm_agent.memory.shared_memory`
    In-process, namespaced key-value store with TTL and pub/sub.

- :mod:`~swarm_agent.memory.state_store`
    Persistent agent state with checkpointing, snapshots, and rollback.
"""

from .shared_memory import (
    ChangeAction,
    ChangeEvent,
    SharedMemoryStore,
)
from .state_store import (
    Checkpoint,
    JSONFileBackend,
    MemoryBackend,
    StateBackend,
    StateStore,
)

__all__ = [
    # shared_memory
    "SharedMemoryStore",
    "ChangeAction",
    "ChangeEvent",
    # state_store
    "StateStore",
    "StateBackend",
    "MemoryBackend",
    "JSONFileBackend",
    "Checkpoint",
]
