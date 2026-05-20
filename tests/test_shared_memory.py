"""Tests for SharedMemoryStore: key-value operations, TTL, namespacing, pub/sub."""

from __future__ import annotations

import asyncio
import sys
import os
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.memory.shared_memory import ChangeAction, ChangeEvent, SharedMemoryStore


# ---------------------------------------------------------------------------
# Basic CRUD
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_set_and_get():
    """set() stores a value that get() retrieves."""
    store = SharedMemoryStore()
    await store.set("ns", "key1", "value1")
    result = await store.get("ns", "key1")
    assert result == "value1"


@pytest.mark.asyncio
async def test_get_default():
    """get() returns default for missing keys."""
    store = SharedMemoryStore()
    result = await store.get("ns", "missing", default="fallback")
    assert result == "fallback"


@pytest.mark.asyncio
async def test_delete():
    """delete() removes a key and returns True if it existed."""
    store = SharedMemoryStore()
    await store.set("ns", "key1", "v1")
    existed = await store.delete("ns", "key1")
    assert existed is True

    result = await store.get("ns", "key1")
    assert result is None

    # Deleting again returns False
    existed2 = await store.delete("ns", "key1")
    assert existed2 is False


@pytest.mark.asyncio
async def test_has():
    """has() returns True for existing keys and False for missing ones."""
    store = SharedMemoryStore()
    await store.set("ns", "k", "v")
    assert await store.has("ns", "k") is True
    assert await store.has("ns", "nope") is False


@pytest.mark.asyncio
async def test_overwrite():
    """Setting the same key overwrites the value."""
    store = SharedMemoryStore()
    await store.set("ns", "k", "old")
    await store.set("ns", "k", "new")
    assert await store.get("ns", "k") == "new"


# ---------------------------------------------------------------------------
# Namespacing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_namespace_isolation():
    """Keys in different namespaces are independent."""
    store = SharedMemoryStore()
    await store.set("ns1", "key", "val1")
    await store.set("ns2", "key", "val2")

    assert await store.get("ns1", "key") == "val1"
    assert await store.get("ns2", "key") == "val2"


@pytest.mark.asyncio
async def test_keys_per_namespace():
    """keys() returns only live keys in the given namespace."""
    store = SharedMemoryStore()
    await store.set("ns", "a", 1)
    await store.set("ns", "b", 2)
    await store.set("other", "c", 3)

    keys = await store.keys("ns")
    assert sorted(keys) == ["a", "b"]


@pytest.mark.asyncio
async def test_namespaces():
    """namespaces() lists all known namespaces."""
    store = SharedMemoryStore()
    await store.set("a", "k", 1)
    await store.set("b", "k", 2)

    ns = await store.namespaces()
    assert sorted(ns) == ["a", "b"]


@pytest.mark.asyncio
async def test_clear_specific_namespace():
    """clear(namespace) removes only that namespace."""
    store = SharedMemoryStore()
    await store.set("keep", "k", 1)
    await store.set("drop", "k", 2)

    await store.clear("drop")
    assert await store.get("keep", "k") == 1
    assert await store.get("drop", "k") is None


@pytest.mark.asyncio
async def test_clear_all():
    """clear(None) removes everything."""
    store = SharedMemoryStore()
    await store.set("a", "k", 1)
    await store.set("b", "k", 2)
    await store.clear()
    assert await store.namespaces() == []


# ---------------------------------------------------------------------------
# TTL
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ttl_expiry():
    """A key with TTL expires after the duration."""
    store = SharedMemoryStore()
    await store.set("ns", "ephemeral", "data", ttl=0.1)

    # Immediately accessible
    assert await store.get("ns", "ephemeral") == "data"

    # After TTL
    await asyncio.sleep(0.15)
    assert await store.get("ns", "ephemeral") is None


@pytest.mark.asyncio
async def test_keys_excludes_expired():
    """keys() does not include expired entries."""
    store = SharedMemoryStore()
    await store.set("ns", "alive", "v")
    await store.set("ns", "dead", "v", ttl=0.05)

    await asyncio.sleep(0.1)
    keys = await store.keys("ns")
    assert "alive" in keys
    assert "dead" not in keys


# ---------------------------------------------------------------------------
# Pub/Sub notifications
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subscribe_receives_set_events():
    """Subscribers receive ChangeEvent on set()."""
    store = SharedMemoryStore()
    events: list[ChangeEvent] = []

    async def callback(event: ChangeEvent) -> None:
        events.append(event)

    sub_id = await store.subscribe("ns", callback)
    await store.set("ns", "k", "v")

    await asyncio.sleep(0.05)  # let event propagate
    assert len(events) == 1
    assert events[0].action == ChangeAction.SET
    assert events[0].new_value == "v"

    await store.unsubscribe(sub_id)


@pytest.mark.asyncio
async def test_subscribe_receives_delete_events():
    """Subscribers receive ChangeEvent on delete()."""
    store = SharedMemoryStore()
    events: list[ChangeEvent] = []

    async def callback(event: ChangeEvent) -> None:
        events.append(event)

    sub_id = await store.subscribe("ns", callback)
    await store.set("ns", "k", "v")
    await store.delete("ns", "k")

    await asyncio.sleep(0.05)
    delete_events = [e for e in events if e.action == ChangeAction.DELETE]
    assert len(delete_events) == 1
    assert delete_events[0].old_value == "v"

    await store.unsubscribe(sub_id)


@pytest.mark.asyncio
async def test_wildcard_subscriber():
    """A subscriber with namespace='*' receives events from all namespaces."""
    store = SharedMemoryStore()
    events: list[ChangeEvent] = []

    async def callback(event: ChangeEvent) -> None:
        events.append(event)

    sub_id = await store.subscribe("*", callback)
    await store.set("a", "k", 1)
    await store.set("b", "k", 2)

    await asyncio.sleep(0.05)
    assert len(events) == 2

    await store.unsubscribe(sub_id)


@pytest.mark.asyncio
async def test_unsubscribe():
    """unsubscribe stops event delivery."""
    store = SharedMemoryStore()
    events: list[ChangeEvent] = []

    async def callback(event: ChangeEvent) -> None:
        events.append(event)

    sub_id = await store.subscribe("ns", callback)
    await store.set("ns", "k", 1)
    await asyncio.sleep(0.05)
    assert len(events) == 1

    await store.unsubscribe(sub_id)
    await store.set("ns", "k2", 2)
    await asyncio.sleep(0.05)
    assert len(events) == 1  # no new events
