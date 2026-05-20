"""
Persistent state storage for agents.

Provides checkpointing, snapshotting, and rollback of arbitrary
agent state dictionaries.  Storage backends are pluggable via the
:class:`StateBackend` protocol; the default is an in-memory backend
suitable for development and testing.

All public methods are ``async``-safe.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


# ---------------------------------------------------------------------------
# Backend protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class StateBackend(Protocol):
    """
    Minimal interface that storage backends must satisfy.

    Implementations need **not** be async – the ``StateStore`` wrapper
    handles concurrency.  If an implementation *is* async it will be
    ``await``-ed automatically.
    """

    def save(self, agent_id: str, key: str, data: bytes) -> None: ...
    def load(self, agent_id: str, key: str) -> bytes | None: ...
    def delete(self, agent_id: str, key: str) -> None: ...
    def list_keys(self, agent_id: str) -> list[str]: ...


# ---------------------------------------------------------------------------
# Built-in backends
# ---------------------------------------------------------------------------


class MemoryBackend:
    """
    In-memory backend (non-persistent).

    Useful for unit tests and ephemeral deployments.
    """

    def __init__(self) -> None:
        self._store: dict[str, dict[str, bytes]] = {}

    def save(self, agent_id: str, key: str, data: bytes) -> None:
        self._store.setdefault(agent_id, {})[key] = data

    def load(self, agent_id: str, key: str) -> bytes | None:
        return self._store.get(agent_id, {}).get(key)

    def delete(self, agent_id: str, key: str) -> None:
        agent = self._store.get(agent_id)
        if agent:
            agent.pop(key, None)

    def list_keys(self, agent_id: str) -> list[str]:
        return list(self._store.get(agent_id, {}).keys())


class JSONFileBackend:
    """
    Simple JSON-file-per-key backend.

    Directory layout::

        base_dir / agent_id / key.json

    Suitable for single-node deployments.  Not safe for concurrent
    writes from multiple processes to the *same* agent/key pair.
    """

    def __init__(self, base_dir: str | Path) -> None:
        self._base = Path(base_dir)
        self._base.mkdir(parents=True, exist_ok=True)

    def _path(self, agent_id: str, key: str) -> Path:
        safe_agent = agent_id.replace("/", "_").replace("..", "_")
        safe_key = key.replace("/", "_").replace("..", "_")
        return self._base / safe_agent / f"{safe_key}.json"

    def save(self, agent_id: str, key: str, data: bytes) -> None:
        p = self._path(agent_id, key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def load(self, agent_id: str, key: str) -> bytes | None:
        p = self._path(agent_id, key)
        return p.read_bytes() if p.exists() else None

    def delete(self, agent_id: str, key: str) -> None:
        p = self._path(agent_id, key)
        if p.exists():
            p.unlink()

    def list_keys(self, agent_id: str) -> list[str]:
        safe_agent = agent_id.replace("/", "_").replace("..", "_")
        d = self._base / safe_agent
        if not d.exists():
            return []
        return [p.stem for p in d.glob("*.json")]


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Checkpoint:
    """A labelled snapshot of an agent's state at a point in time."""
    checkpoint_id: str
    agent_id: str
    state: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# StateStore
# ---------------------------------------------------------------------------


class StateStore:
    """
    High-level API for agent state persistence.

    Features:
    - Save / load the full agent state dict.
    - Named checkpoints with rollback support.
    - Point-in-time snapshots.
    - Pluggable storage backend.

    Example::

        store = StateStore()
        await store.save_state("agent-1", {"step": 42, "memory": [1, 2, 3]})
        state = await store.load_state("agent-1")

        ckpt = await store.checkpoint("agent-1", label="before_experiment")
        # ... mutate state ...
        await store.rollback("agent-1", ckpt.checkpoint_id)
    """

    # internal key used for the "current" state
    _CURRENT_KEY = "__current__"
    # internal key prefix for checkpoints
    _CKPT_PREFIX = "__ckpt__"

    def __init__(
        self,
        backend: StateBackend | None = None,
        max_checkpoints: int = 50,
    ) -> None:
        """
        Parameters:
            backend: Storage backend.  Defaults to :class:`MemoryBackend`.
            max_checkpoints: Rolling limit per agent (oldest are pruned).
        """
        self._backend: StateBackend = backend or MemoryBackend()
        self._max_checkpoints = max_checkpoints
        self._lock = asyncio.Lock()

    # -- state CRUD ----------------------------------------------------------

    async def save_state(
        self,
        agent_id: str,
        state: dict[str, Any],
    ) -> None:
        """
        Persist the full state dict for *agent_id*.

        Overwrites any previously saved state (but not checkpoints).
        """
        data = json.dumps(state, default=str).encode()
        async with self._lock:
            self._backend.save(agent_id, self._CURRENT_KEY, data)

    async def load_state(
        self,
        agent_id: str,
    ) -> dict[str, Any] | None:
        """
        Load the current state dict for *agent_id*, or ``None`` if none
        has been saved.
        """
        async with self._lock:
            raw = self._backend.load(agent_id, self._CURRENT_KEY)
        if raw is None:
            return None
        return json.loads(raw)

    async def delete_state(self, agent_id: str) -> None:
        """Remove the current state **and** all checkpoints for *agent_id*."""
        async with self._lock:
            for key in self._backend.list_keys(agent_id):
                self._backend.delete(agent_id, key)

    # -- checkpoints ---------------------------------------------------------

    async def checkpoint(
        self,
        agent_id: str,
        label: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Checkpoint:
        """
        Create a named checkpoint of the current state.

        Parameters:
            agent_id: Agent identifier.
            label: Human-readable label (stored in metadata).
            metadata: Arbitrary extra data to attach.

        Raises:
            RuntimeError: If no current state exists for *agent_id*.
        """
        async with self._lock:
            raw = self._backend.load(agent_id, self._CURRENT_KEY)
            if raw is None:
                raise RuntimeError(
                    f"No current state for agent '{agent_id}' – "
                    "call save_state() first."
                )
            state = json.loads(raw)

        ckpt_id = uuid.uuid4().hex
        meta = dict(metadata or {})
        meta["label"] = label

        ckpt = Checkpoint(
            checkpoint_id=ckpt_id,
            agent_id=agent_id,
            state=copy.deepcopy(state),
            metadata=meta,
        )

        ckpt_key = f"{self._CKPT_PREFIX}{ckpt_id}"
        data = json.dumps(
            {
                "checkpoint_id": ckpt.checkpoint_id,
                "agent_id": ckpt.agent_id,
                "state": ckpt.state,
                "metadata": ckpt.metadata,
                "created_at": ckpt.created_at,
            },
            default=str,
        ).encode()

        async with self._lock:
            self._backend.save(agent_id, ckpt_key, data)
            await self._prune_checkpoints(agent_id)

        return ckpt

    async def rollback(
        self,
        agent_id: str,
        checkpoint_id: str,
    ) -> dict[str, Any]:
        """
        Restore agent state from a checkpoint.

        The **current** state is replaced with the checkpoint contents.

        Returns the restored state dict.

        Raises:
            KeyError: If the checkpoint does not exist.
        """
        ckpt = await self.get_checkpoint(agent_id, checkpoint_id)
        if ckpt is None:
            raise KeyError(
                f"Checkpoint '{checkpoint_id}' not found for agent '{agent_id}'."
            )
        await self.save_state(agent_id, ckpt.state)
        return ckpt.state

    async def get_checkpoint(
        self,
        agent_id: str,
        checkpoint_id: str,
    ) -> Checkpoint | None:
        """Retrieve a single checkpoint, or ``None``."""
        ckpt_key = f"{self._CKPT_PREFIX}{checkpoint_id}"
        async with self._lock:
            raw = self._backend.load(agent_id, ckpt_key)
        if raw is None:
            return None
        obj = json.loads(raw)
        return Checkpoint(
            checkpoint_id=obj["checkpoint_id"],
            agent_id=obj["agent_id"],
            state=obj["state"],
            metadata=obj.get("metadata", {}),
            created_at=obj.get("created_at", 0.0),
        )

    async def list_checkpoints(self, agent_id: str) -> list[Checkpoint]:
        """Return all checkpoints for *agent_id*, newest first."""
        async with self._lock:
            keys = self._backend.list_keys(agent_id)
        ckpts: list[Checkpoint] = []
        for key in keys:
            if key.startswith(self._CKPT_PREFIX):
                ckpt = await self.get_checkpoint(
                    agent_id, key[len(self._CKPT_PREFIX):]
                )
                if ckpt is not None:
                    ckpts.append(ckpt)
        ckpts.sort(key=lambda c: c.created_at, reverse=True)
        return ckpts

    async def delete_checkpoint(
        self,
        agent_id: str,
        checkpoint_id: str,
    ) -> bool:
        """Remove a single checkpoint. Returns ``True`` if it existed."""
        ckpt_key = f"{self._CKPT_PREFIX}{checkpoint_id}"
        async with self._lock:
            existed = self._backend.load(agent_id, ckpt_key) is not None
            if existed:
                self._backend.delete(agent_id, ckpt_key)
        return existed

    # -- snapshots -----------------------------------------------------------

    async def snapshot(self, agent_id: str) -> dict[str, Any]:
        """
        Return a deep copy of the current state **without** creating a
        checkpoint in the backend.

        Useful for in-memory inspection / comparison.
        """
        state = await self.load_state(agent_id)
        if state is None:
            return {}
        return copy.deepcopy(state)

    # -- internals -----------------------------------------------------------

    async def _prune_checkpoints(self, agent_id: str) -> None:
        """Keep only the newest ``max_checkpoints`` checkpoints."""
        async with self._lock:
            keys = [
                k for k in self._backend.list_keys(agent_id)
                if k.startswith(self._CKPT_PREFIX)
            ]
        if len(keys) <= self._max_checkpoints:
            return

        # load all to sort by time
        ckpts: list[tuple[str, float]] = []
        for key in keys:
            async with self._lock:
                raw = self._backend.load(agent_id, key)
            if raw:
                obj = json.loads(raw)
                ckpts.append((key, obj.get("created_at", 0.0)))
        ckpts.sort(key=lambda t: t[1])

        # delete oldest
        to_remove = ckpts[: len(ckpts) - self._max_checkpoints]
        for key, _ in to_remove:
            async with self._lock:
                self._backend.delete(agent_id, key)
