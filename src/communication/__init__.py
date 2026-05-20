"""
SwarmAgent — Communication Layer
=================================

Public API surface for the ``swarm-agent.communication`` package.

Provides two main components:

* **MessageBus** — async pub/sub with topic-based routing, message filtering,
  delivery guarantees, and a dead letter queue.
* **AgentProtocol** — high-level inter-agent communication protocol with
  request/response, broadcast, and multicast semantics.

Quick start::

    from swarm_agent.communication import MessageBus, AgentProtocol

    bus = MessageBus()
    bus.subscribe("task.*", my_handler)

    proto = AgentProtocol(bus, agent_id="agent-1")
    await proto.start()
    reply = await proto.request("agent-2", query_msg)
"""

from .agent_protocol import (
    AgentGroup,
    AgentProtocol,
    deserialize_message,
    from_wire,
    serialize_message,
    to_wire,
)
from .message_bus import (
    DeadLetter,
    DeliveryAttempt,
    DeliveryHandler,
    MessageBus,
    MessageFilter,
)

__all__ = [
    # Message bus
    "MessageBus",
    "MessageFilter",
    "DeliveryHandler",
    "DeliveryAttempt",
    "DeadLetter",
    # Agent protocol
    "AgentProtocol",
    "AgentGroup",
    # Serialization
    "serialize_message",
    "deserialize_message",
    "to_wire",
    "from_wire",
]
