"""
Shared memory store for multi-agent communication.

Provides an in-process, asyncio-based key-value store with:
- Namespace isolation per agent/topic
- Per-key TTL with automatic expiry
- Pub/sub notifications on key mutations

All public methods are ``async``-safe and can be called from any
running task without external locking.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

SubscriberCallback = Callable[["ChangeEvent"], Coroutine[Any, Any, None]]


class ChangeAction(str, Enum):
    """What happened to a key."""
    SET = "set"
    DELETE = "delete"
    EXPIRED = "expired"


@dataclass(frozen=True, slots=True)
class ChangeEvent:
    """Published to subscribers on every mutation."""
    namespace: str
    key: str
    action: ChangeAction
    old_value: Any | None = None
    new_value: Any | None = None
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class _Entry:
    """Internal wrapper around a stored value."""
    value: Any
    expires_at: float | None  # None == no TTL


# ---------------------------------------------------------------------------
# SharedMemoryStore
# ---------------------------------------------------------------------------


class SharedMemoryStore:
    """
    Asyncio-friendly, namespaced key-value store with TTL and pub/sub.

    Example::

        store = SharedMemoryStore()
        await store.set("agent-1", "status", "running", ttl=30.0)
        value = await store.get("agent-1", "status")

        sub_id = await store.subscribe("*", my_callback)
        # my_callback receives ChangeEvent on every mutation
        await store.unsubscribe(sub_id)
    """

    def __init__(self, gc_interval: float = 10.0) -> None:
        self._data: dict[str, dict[str, _Entry]] = {}
        self._lock = asyncio.Lock()
        self._subscribers: dict[str, tuple[str, SubscriberCallback]] = {}
        # namespace -> {key -> set(sub_id)}  or  "*" -> {sub_id}
        self._sub_index: dict[str, dict[str, set[str]]] = {}
        self._gc_interval = gc_interval
        self._gc_task: asyncio.Task | None = None

    # -- lifecycle -----------------------------------------------------------

    async def start(self) -> None:
        """Start the background garbage-collection loop."""
        if self._gc_task is None:
            self._gc_task = asyncio.create_task(self._gc_loop())

    async def close(self) -> None:
        """Stop the background GC loop."""
        if self._gc_task is not None:
            self._gc_task.cancel()
            try:
                await self._gc_task
            except asyncio.CancelledError:
                pass
            self._gc_task = None

    # -- CRUD ----------------------------------------------------------------

    async def set(
        self,
        namespace: str,
        key: str,
        value: Any,
        ttl: float | None = None,
    ) -> None:
        """
        Set *key* inside *namespace* to *value*.

        Parameters:
            namespace: Logical bucket (e.g. agent id).
            key: Key within the namespace.
            value: Any picklable Python object.
            ttl: Optional seconds until automatic expiry.
        """
        expires_at = time.time() + ttl if ttl is not None else None
        old_value: Any | None = None

        async with self._lock:
            ns = self._data.setdefault(namespace, {})
            if key in ns:
                old_value = ns[key].value
            ns[key] = _Entry(value=value, expires_at=expires_at)

        await self._publish(ChangeEvent(
            namespace=namespace,
            key=key,
            action=ChangeAction.SET,
            old_value=old_value,
            new_value=value,
        ))

    async def get(
        self,
        namespace: str,
        key: str,
        default: Any | None = None,
    ) -> Any | None:
        """Return value for *key* in *namespace*, or *default*."""
        async with self._lock:
            entry = self._data.get(namespace, {}).get(key)
            if entry is None:
                return default
            if entry.expires_at is not None and entry.expires_at < time.time():
                # expired – lazily remove
                del self._data[namespace][key]
                return default
            return entry.value

    async def delete(self, namespace: str, key: str) -> bool:
        """
        Delete *key* from *namespace*.

        Returns ``True`` if the key existed, ``False`` otherwise.
        """
        old_value: Any | None = None
        existed = False

        async with self._lock:
            ns = self._data.get(namespace)
            if ns and key in ns:
                old_value = ns.pop(key).value
                existed = True
                if not ns:
                    del self._data[namespace]

        if existed:
            await self._publish(ChangeEvent(
                namespace=namespace,
                key=key,
                action=ChangeAction.DELETE,
                old_value=old_value,
            ))
        return existed

    async def has(self, namespace: str, key: str) -> bool:
        """Check whether *key* exists and is not expired."""
        return (await self.get(namespace, key, default=_SENTINEL)) is not _SENTINEL

    async def keys(self, namespace: str) -> list[str]:
        """Return all live keys in *namespace*."""
        async with self._lock:
            ns = self._data.get(namespace, {})
            now = time.time()
            return [
                k for k, e in ns.items()
                if e.expires_at is None or e.expires_at >= now
            ]

    async def namespaces(self) -> list[str]:
        """Return all known namespaces."""
        async with self._lock:
            return list(self._data.keys())

    async def clear(self, namespace: str | None = None) -> None:
        """
        Clear all keys, optionally limited to *namespace*.
        """
        async with self._lock:
            if namespace is None:
                self._data.clear()
            else:
                self._data.pop(namespace, None)

    # -- pub/sub -------------------------------------------------------------

    async def subscribe(
        self,
        namespace: str,
        callback: SubscriberCallback,
    ) -> str:
        """
        Register *callback* for changes in *namespace*.

        Use ``namespace="*"`` to receive **all** events.

        Returns a subscription id (pass to :meth:`unsubscribe`).
        """
        sub_id = uuid.uuid4().hex
        async with self._lock:
            self._subscribers[sub_id] = (namespace, callback)
            self._sub_index.setdefault(namespace, {}).setdefault("_ids", set()).add(sub_id)
        return sub_id

    async def unsubscribe(self, sub_id: str) -> bool:
        """Remove a subscription. Returns ``True`` if it existed."""
        async with self._lock:
            entry = self._subscribers.pop(sub_id, None)
            if entry is None:
                return False
            ns, _ = entry
            ids = self._sub_index.get(ns, {}).get("_ids")
            if ids:
                ids.discard(sub_id)
                if not ids:
                    self._sub_index.pop(ns, None)
            return True

    async def _publish(self, event: ChangeEvent) -> None:
        """Fan-out *event* to matching subscribers (outside the lock)."""
        targets: list[SubscriberCallback] = []
        async with self._lock:
            # wildcard
            for sub_id in list(self._sub_index.get("*", {}).get("_ids", set())):
                if sub_id in self._subscribers:
                    targets.append(self._subscribers[sub_id][1])
            # namespace-specific
            for sub_id in list(self._sub_index.get(event.namespace, {}).get("_ids", set())):
                if sub_id in self._subscribers:
                    targets.append(self._subscribers[sub_id][1])

        for cb in targets:
            try:
                await cb(event)
            except Exception:
                # subscriber errors must not break the store
                pass

    # -- GC ------------------------------------------------------------------

    async def _gc_loop(self) -> None:
        """Periodically purge expired keys."""
        while True:
            await asyncio.sleep(self._gc_interval)
            now = time.time()
            async with self._lock:
                for ns_name in list(self._data):
                    ns = self._data[ns_name]
                    expired_keys = [
                        k for k, e in ns.items()
                        if e.expires_at is not None and e.expires_at < now
                    ]
                    for k in expired_keys:
                        entry = ns.pop(k)
                        # publish outside lock would be cleaner but
                        # for GC we accept a best-effort inline notify
                        asyncio.create_task(self._publish(ChangeEvent(
                            namespace=ns_name,
                            key=k,
                            action=ChangeAction.EXPIRED,
                            old_value=entry.value,
                        )))
                    if not ns:
                        del self._data[ns_name]


# sentinel for `has()` checks
_SENTINEL = object()
