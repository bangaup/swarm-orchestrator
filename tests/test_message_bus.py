"""Tests for MessageBus: pub/sub, topic routing, dead letter queue."""

from __future__ import annotations

import asyncio
import sys
import os

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.core.agent_state import AgentMessage, MessageType
from src.communication.message_bus import DeadLetter, MessageBus


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _msg(sender: str = "s1", body: dict | None = None) -> AgentMessage:
    return AgentMessage(
        message_type=MessageType.EVENT,
        sender_id=sender,
        body=body or {"data": "test"},
    )


# ---------------------------------------------------------------------------
# Basic pub/sub
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_delivers_to_subscriber():
    """A published message is delivered to a matching subscriber."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    bus.subscribe("tasks.completed", handler, subscriber_id="sub-1")
    accepted = await bus.publish("tasks.completed", _msg())

    assert accepted == 1
    assert len(received) == 1
    assert received[0].sender_id == "s1"

    await bus.shutdown()


@pytest.mark.asyncio
async def test_no_delivery_for_non_matching_topic():
    """A message on a non-matching topic is not delivered."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    bus.subscribe("tasks.completed", handler, subscriber_id="sub-1")
    await bus.publish("other.topic", _msg())

    assert len(received) == 0
    await bus.shutdown()


# ---------------------------------------------------------------------------
# Wildcard routing
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_single_wildcard_routing():
    """`*` matches a single topic segment."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    bus.subscribe("task.*", handler, subscriber_id="sub-wild")
    await bus.publish("task.completed", _msg())

    assert len(received) == 1
    await bus.shutdown()


@pytest.mark.asyncio
async def test_deep_wildcard_routing():
    """`**` matches any number of segments."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    bus.subscribe("**", handler, subscriber_id="sub-all")
    await bus.publish("any.deep.topic.here", _msg())

    assert len(received) == 1
    await bus.shutdown()


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_message_filter_blocks_delivery():
    """A filter that returns False prevents delivery."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    # Only accept messages from sender "allowed"
    bus.subscribe(
        "events.**",
        handler,
        subscriber_id="filtered",
        filters=[lambda m: m.sender_id == "allowed"],
    )

    await bus.publish("events.test", _msg(sender="blocked"))
    assert len(received) == 0

    await bus.publish("events.test", _msg(sender="allowed"))
    assert len(received) == 1

    await bus.shutdown()


# ---------------------------------------------------------------------------
# Unsubscribe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_unsubscribe_stops_delivery():
    """After unsubscribe, no more messages are delivered."""
    bus = MessageBus()
    received: list[AgentMessage] = []

    async def handler(msg: AgentMessage) -> None:
        received.append(msg)

    bus.subscribe("t", handler, subscriber_id="sub-u")
    await bus.publish("t", _msg())
    assert len(received) == 1

    bus.unsubscribe("sub-u")
    await bus.publish("t", _msg())
    assert len(received) == 1  # no new delivery

    await bus.shutdown()


@pytest.mark.asyncio
async def test_unsubscribe_nonexistent_raises():
    """Unsubscribing a nonexistent subscriber raises KeyError."""
    bus = MessageBus()
    with pytest.raises(KeyError):
        bus.unsubscribe("ghost")


# ---------------------------------------------------------------------------
# Dead letter queue
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dead_letter_on_permanent_failure():
    """Messages that exhaust retries land in the dead letter queue."""
    bus = MessageBus(retry_delay_s=0.01, max_retries=1)

    async def failing_handler(msg: AgentMessage) -> None:
        raise RuntimeError("always fails")

    bus.subscribe("fail.topic", failing_handler, subscriber_id="sub-fail")
    await bus.publish("fail.topic", _msg())

    # Give retry workers time to process
    await asyncio.sleep(0.3)

    assert bus.failed_count >= 1
    assert len(bus.dead_letters) >= 1
    assert bus.dead_letters[0].topic == "fail.topic"

    await bus.shutdown()


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_publish_statistics():
    """Published and delivered counts are tracked."""
    bus = MessageBus()

    async def ok(msg: AgentMessage) -> None:
        pass

    bus.subscribe("stat.**", ok, subscriber_id="stat-sub")
    await bus.publish("stat.a", _msg())
    await bus.publish("stat.b", _msg())

    assert bus.published_count == 2
    assert bus.delivered_count == 2

    await bus.shutdown()
