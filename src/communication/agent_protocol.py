"""
SwarmAgent — Agent Communication Protocol
==========================================

High-level communication primitives built on top of the ``MessageBus``.

Provides the four core inter-agent communication patterns:

* **Request / Response** — send a query to a specific agent and await its reply.
* **Broadcast** — fan-out a message to all agents on the bus.
* **Multicast** — send to a named group of agents.
* **Message serialization** — ``to_wire`` / ``from_wire`` helpers for
  cross-process transport.

All I/O is ``asyncio``-native.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine

from ..core.agent_state import AgentMessage, MessageType
from .message_bus import MessageBus

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

MessageHandler = Callable[[AgentMessage], Coroutine[Any, Any, AgentMessage | None]]
"""Async callback that processes an inbound message and optionally replies."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_REQUEST_TIMEOUT_S: float = 60.0
BROADCAST_TOPIC = "broadcast"
MULTICAST_TOPIC_PREFIX = "multicast"


# ---------------------------------------------------------------------------
# Wire format helpers (serialization / deserialization)
# ---------------------------------------------------------------------------


def serialize_message(message: AgentMessage) -> bytes:
    """
    Serialize an ``AgentMessage`` into a UTF-8 JSON byte string.

    Compatible with the Pydantic ``model_dump`` interface.
    """
    payload = message.model_dump(mode="json")
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


def deserialize_message(data: bytes) -> AgentMessage:
    """
    Deserialize a UTF-8 JSON byte string back into an ``AgentMessage``.

    Raises ``json.JSONDecodeError`` or ``pydantic.ValidationError`` on
    malformed input.
    """
    payload = json.loads(data.decode("utf-8"))
    return AgentMessage.model_validate(payload)


def to_wire(message: AgentMessage) -> dict[str, Any]:
    """
    Convert *message* to a JSON-safe dict ready for network transport.

    Alias for ``message.model_dump(mode="json")`` but provided as an
    explicit protocol-level contract so callers don't depend on Pydantic
    internals.
    """
    return message.model_dump(mode="json")


def from_wire(data: dict[str, Any]) -> AgentMessage:
    """
    Reconstruct an ``AgentMessage`` from a wire-format dict.

    Raises ``pydantic.ValidationError`` on invalid data.
    """
    return AgentMessage.model_validate(data)


# ---------------------------------------------------------------------------
# Agent Group
# ---------------------------------------------------------------------------


@dataclass
class AgentGroup:
    """A named set of agent IDs used for multicast addressing."""

    name: str
    members: set[str] = field(default_factory=set)

    def add(self, agent_id: str) -> None:
        """Add an agent to the group."""
        self.members.add(agent_id)

    def remove(self, agent_id: str) -> None:
        """Remove an agent from the group.  Raises ``KeyError`` if absent."""
        self.members.discard(agent_id)

    def contains(self, agent_id: str) -> bool:
        """Check membership."""
        return agent_id in self.members


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


class AgentProtocol:
    """
    High-level inter-agent communication protocol.

    Wraps a ``MessageBus`` and provides request/response, broadcast, and
    multicast semantics with built-in timeout handling and reply correlation.

    Usage::

        bus = MessageBus()
        proto = AgentProtocol(bus, agent_id="agent-1")

        # Register a handler for incoming messages
        proto.register_handler(my_handler)

        # Request/response
        reply = await proto.request("agent-2", query_message, timeout_s=30)

        # Broadcast
        await proto.broadcast(announcement_message)

        # Multicast
        proto.create_group("workers", {"agent-2", "agent-3"})
        await proto.multicast("workers", task_message)
    """

    def __init__(
        self,
        bus: MessageBus,
        agent_id: str,
        *,
        default_timeout_s: float = DEFAULT_REQUEST_TIMEOUT_S,
    ) -> None:
        self._bus = bus
        self._agent_id = agent_id
        self._default_timeout_s = default_timeout_s

        # Registered inbound message handler
        self._handler: MessageHandler | None = None

        # Pending request/response correlation: correlation_id -> Future
        self._pending: dict[str, asyncio.Future[AgentMessage]] = {}

        # Agent groups for multicast
        self._groups: dict[str, AgentGroup] = {}

        # Subscribe to own direct topic + broadcast + multicast channels
        self._direct_sub_id: str | None = None
        self._broadcast_sub_id: str | None = None
        self._multicast_sub_ids: dict[str, str] = {}

    # -- Lifecycle ----------------------------------------------------------

    async def start(self) -> None:
        """
        Subscribe the protocol's internal handlers to the message bus.

        Must be called before any messages can be received.
        """
        # Direct messages to this agent
        self._direct_sub_id = self._bus.subscribe(
            topic_pattern=f"agent.{self._agent_id}",
            handler=self._handle_inbound,
            subscriber_id=f"proto-direct-{self._agent_id}",
        )
        # Broadcast channel
        self._broadcast_sub_id = self._bus.subscribe(
            topic_pattern=BROADCAST_TOPIC,
            handler=self._handle_inbound,
            subscriber_id=f"proto-bcast-{self._agent_id}",
        )
        logger.info("AgentProtocol '%s' started", self._agent_id)

    async def stop(self) -> None:
        """Unsubscribe all internal handlers and cancel pending requests."""
        if self._direct_sub_id:
            self._bus.unsubscribe(self._direct_sub_id)
            self._direct_sub_id = None
        if self._broadcast_sub_id:
            self._bus.unsubscribe(self._broadcast_sub_id)
            self._broadcast_sub_id = None
        for _, sub_id in self._multicast_sub_ids.items():
            try:
                self._bus.unsubscribe(sub_id)
            except KeyError:
                pass
        self._multicast_sub_ids.clear()

        # Cancel pending futures
        for fut in self._pending.values():
            if not fut.done():
                fut.cancel()
        self._pending.clear()

        logger.info("AgentProtocol '%s' stopped", self._agent_id)

    # -- Handler registration -----------------------------------------------

    def register_handler(self, handler: MessageHandler) -> None:
        """
        Register the async callback that processes inbound messages.

        If the handler returns an ``AgentMessage``, it is sent back as a
        reply (when the original was a request with ``reply_to`` set).
        """
        self._handler = handler

    # -- Request / Response -------------------------------------------------

    async def request(
        self,
        target_agent_id: str,
        message: AgentMessage,
        *,
        timeout_s: float | None = None,
    ) -> AgentMessage:
        """
        Send a request to *target_agent_id* and wait for a response.

        Parameters
        ----------
        target_agent_id:
            The recipient's agent ID.
        message:
            The request message.  ``message_type`` should be ``QUERY`` or
            ``COMMAND``.  The method will populate ``correlation_id`` and
            ``reply_to`` automatically.
        timeout_s:
            Max seconds to wait for a reply.  Defaults to the protocol-level
            ``default_timeout_s``.

        Returns
        -------
        The reply ``AgentMessage``.

        Raises
        ------
        asyncio.TimeoutError
            If the reply does not arrive within the timeout.
        """
        timeout = timeout_s or self._default_timeout_s

        # Stamp correlation metadata
        correlation_id = message.correlation_id or str(uuid.uuid4())
        message.correlation_id = correlation_id
        message.reply_to = f"agent.{self._agent_id}"
        message.sender_id = self._agent_id
        message.receiver_id = target_agent_id

        # Create a future for the reply
        reply_future: asyncio.Future[AgentMessage] = asyncio.get_event_loop().create_future()
        self._pending[correlation_id] = reply_future

        try:
            # Publish to the target's direct topic
            await self._bus.publish(
                f"agent.{target_agent_id}", message, timeout_s=timeout,
            )
            # Await reply
            reply = await asyncio.wait_for(reply_future, timeout=timeout)
            return reply
        except asyncio.TimeoutError:
            logger.warning(
                "Request %s to '%s' timed out after %.1fs",
                correlation_id,
                target_agent_id,
                timeout,
            )
            raise
        finally:
            self._pending.pop(correlation_id, None)

    # -- Reply --------------------------------------------------------------

    async def reply(
        self,
        original: AgentMessage,
        response: AgentMessage,
    ) -> None:
        """
        Send a reply message back to the originator of *original*.

        Populates ``correlation_id`` and ``receiver_id`` from the original
        message's ``reply_to`` and ``sender_id``.
        """
        response.correlation_id = original.correlation_id
        response.sender_id = self._agent_id
        if original.reply_to:
            target_topic = original.reply_to
        else:
            target_topic = f"agent.{original.sender_id}"

        await self._bus.publish(target_topic, response)

    # -- Broadcast ----------------------------------------------------------

    async def broadcast(self, message: AgentMessage) -> int:
        """
        Broadcast *message* to every agent subscribed to the broadcast topic.

        Returns the number of subscribers that accepted the message.
        """
        message.sender_id = self._agent_id
        message.message_type = MessageType.BROADCAST
        return await self._bus.publish(BROADCAST_TOPIC, message)

    # -- Multicast ----------------------------------------------------------

    def create_group(self, group_name: str, members: set[str] | None = None) -> AgentGroup:
        """
        Create (or retrieve) a named multicast group.

        Parameters
        ----------
        group_name:
            Unique name for the group.
        members:
            Optional initial set of agent IDs.
        """
        if group_name in self._groups:
            grp = self._groups[group_name]
            if members:
                grp.members.update(members)
            return grp

        grp = AgentGroup(name=group_name, members=members or set())
        self._groups[group_name] = grp

        # Subscribe to the multicast topic so group members receive messages
        topic = f"{MULTICAST_TOPIC_PREFIX}.{group_name}"
        sub_id = self._bus.subscribe(
            topic_pattern=topic,
            handler=self._handle_inbound,
            subscriber_id=f"proto-mcast-{self._agent_id}-{group_name}",
        )
        self._multicast_sub_ids[group_name] = sub_id
        return grp

    def join_group(self, group_name: str) -> None:
        """Add ``self.agent_id`` to the named multicast group."""
        if group_name not in self._groups:
            self.create_group(group_name)
        self._groups[group_name].add(self._agent_id)

    def leave_group(self, group_name: str) -> None:
        """Remove ``self.agent_id`` from the named multicast group."""
        if group_name in self._groups:
            self._groups[group_name].remove(self._agent_id)

    async def multicast(
        self,
        group_name: str,
        message: AgentMessage,
    ) -> int:
        """
        Send *message* to all members of the named multicast group.

        Only agents that are members will receive the message.  Returns the
        number of subscribers that accepted the message.
        """
        if group_name not in self._groups:
            raise KeyError(f"Group '{group_name}' does not exist")

        message.sender_id = self._agent_id
        message.receiver_id = group_name
        topic = f"{MULTICAST_TOPIC_PREFIX}.{group_name}"

        # Enrich metadata with group membership for downstream filtering
        message.metadata["multicast_group"] = group_name
        message.metadata["group_members"] = sorted(self._groups[group_name].members)

        return await self._bus.publish(topic, message)

    # -- Internal -----------------------------------------------------------

    async def _handle_inbound(self, message: AgentMessage) -> None:
        """
        Bus-level delivery callback.

        Routes messages to either the pending reply future (if it is a
        correlated response) or to the registered application handler.
        """
        # If this is a reply to one of our outstanding requests
        if (
            message.correlation_id
            and message.correlation_id in self._pending
        ):
            fut = self._pending[message.correlation_id]
            if not fut.done():
                fut.set_result(message)
            return

        # Otherwise delegate to the application handler
        if self._handler is not None:
            try:
                reply = await self._handler(message)
                if reply is not None and message.reply_to:
                    await self.reply(message, reply)
            except Exception:
                logger.exception(
                    "Handler error for message %s", message.message_id,
                )
        else:
            logger.debug(
                "No handler registered; dropping message %s",
                message.message_id,
            )

    # -- Convenience factories ----------------------------------------------

    @staticmethod
    def make_message(
        message_type: MessageType,
        subject: str = "",
        body: dict[str, Any] | None = None,
        *,
        sender_id: str = "",
        receiver_id: str | None = None,
        correlation_id: str | None = None,
        reply_to: str | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AgentMessage:
        """
        Factory for building an ``AgentMessage`` with sensible defaults.

        Convenience wrapper so callers don't need to import the Pydantic
        model directly.
        """
        return AgentMessage(
            message_type=message_type,
            sender_id=sender_id,
            receiver_id=receiver_id,
            subject=subject,
            body=body or {},
            correlation_id=correlation_id,
            reply_to=reply_to,
            ttl_s=ttl_s,
            metadata=metadata or {},
        )

    @staticmethod
    def make_query(
        subject: str,
        body: dict[str, Any],
        *,
        sender_id: str = "",
    ) -> AgentMessage:
        """Shortcut to create a QUERY message."""
        return AgentProtocol.make_message(
            message_type=MessageType.QUERY,
            subject=subject,
            body=body,
            sender_id=sender_id,
        )

    @staticmethod
    def make_command(
        subject: str,
        body: dict[str, Any],
        *,
        sender_id: str = "",
    ) -> AgentMessage:
        """Shortcut to create a COMMAND message."""
        return AgentProtocol.make_message(
            message_type=MessageType.COMMAND,
            subject=subject,
            body=body,
            sender_id=sender_id,
        )

    @staticmethod
    def make_event(
        subject: str,
        body: dict[str, Any],
        *,
        sender_id: str = "",
    ) -> AgentMessage:
        """Shortcut to create an EVENT message."""
        return AgentProtocol.make_message(
            message_type=MessageType.EVENT,
            subject=subject,
            body=body,
            sender_id=sender_id,
        )

    # -- Dunder -------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f"AgentProtocol(agent_id='{self._agent_id}', "
            f"groups={list(self._groups.keys())}, "
            f"pending={len(self._pending)})"
        )
