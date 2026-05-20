"""
SwarmAgent — Message Bus
========================

Async pub/sub message bus with topic-based routing, message filtering,
delivery guarantees, and a dead letter queue for undeliverable messages.

Design
------
* **Topic-based routing** — messages are published to hierarchical dot-delimited
  topics (e.g. ``task.coder.completed``).  Subscribers can use exact topics or
  wildcard globs (``task.*``, ``**``).
* **Message filtering** — subscribers attach predicate filters; only messages
  that pass *all* filters are delivered.
* **Delivery guarantees** — at-least-once semantics with per-subscriber retry
  queues.  Messages that exhaust retries land in the *dead letter queue*.
* **Dead letter queue** — bounded, inspectable queue of permanently failed
  messages with their error history.

All I/O is ``asyncio``-native and safe for concurrent tasks.
"""

from __future__ import annotations

import asyncio
import fnmatch
import logging
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Coroutine, TypeVar

from ..core.agent_state import AgentMessage, MessageType

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

MessageFilter = Callable[[AgentMessage], bool]
"""Predicate that returns ``True`` when a message should be delivered."""

DeliveryHandler = Callable[[AgentMessage], Coroutine[Any, Any, None]]
"""Async callback invoked when a message is delivered to a subscriber."""

T = TypeVar("T")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_MAX_RETRIES: int = 3
DEFAULT_RETRY_DELAY_S: float = 1.0
DEFAULT_DEAD_LETTER_CAPACITY: int = 10_000
WILDCARD = "*"
DEEP_WILDCARD = "**"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class DeliveryAttempt:
    """Record of a single delivery attempt."""

    timestamp: datetime
    success: bool
    error: str | None = None


@dataclass
class DeadLetter:
    """A message that could not be delivered after exhausting retries."""

    message: AgentMessage
    topic: str
    subscriber_id: str
    attempts: list[DeliveryAttempt] = field(default_factory=list)
    last_error: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class _Subscriber:
    """Internal representation of a topic subscription."""

    subscriber_id: str
    topic_pattern: str
    handler: DeliveryHandler
    filters: list[MessageFilter] = field(default_factory=list)
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_delay_s: float = DEFAULT_RETRY_DELAY_S


@dataclass
class _PendingDelivery:
    """A message waiting in a subscriber's retry queue."""

    message: AgentMessage
    topic: str
    remaining_retries: int
    last_error: str = ""


# ---------------------------------------------------------------------------
# Message Bus
# ---------------------------------------------------------------------------


class MessageBus:
    """
    Async pub/sub message bus with topic-based routing.

    Usage::

        bus = MessageBus()
        bus.subscribe("task.*", my_handler, subscriber_id="agent-1")
        await bus.publish("task.coder.completed", some_message)
        ...
        await bus.shutdown()
    """

    def __init__(
        self,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_delay_s: float = DEFAULT_RETRY_DELAY_S,
        dead_letter_capacity: int = DEFAULT_DEAD_LETTER_CAPACITY,
    ) -> None:
        self._subscribers: dict[str, _Subscriber] = {}
        # topic_pattern -> list[sub_id]
        self._topic_index: dict[str, list[str]] = defaultdict(list)

        self._max_retries = max_retries
        self._retry_delay_s = retry_delay_s

        # Dead letter queue (bounded ring buffer)
        self._dead_letters: list[DeadLetter] = []
        self._dead_letter_capacity = dead_letter_capacity

        # Retry queues per subscriber
        self._retry_queues: dict[str, asyncio.Queue[_PendingDelivery]] = {}
        self._retry_tasks: dict[str, asyncio.Task] = {}

        # Publication ordering
        self._publish_lock = asyncio.Lock()

        # Statistics
        self._published_count: int = 0
        self._delivered_count: int = 0
        self._failed_count: int = 0

        self._shutdown = False

    # -- Properties ---------------------------------------------------------

    @property
    def published_count(self) -> int:
        """Total number of messages published to the bus."""
        return self._published_count

    @property
    def delivered_count(self) -> int:
        """Total successful deliveries."""
        return self._delivered_count

    @property
    def failed_count(self) -> int:
        """Total permanently failed deliveries (messages in DLQ)."""
        return self._failed_count

    @property
    def dead_letters(self) -> list[DeadLetter]:
        """Snapshot of the dead letter queue."""
        return list(self._dead_letters)

    # -- Subscription -------------------------------------------------------

    def subscribe(
        self,
        topic_pattern: str,
        handler: DeliveryHandler,
        *,
        subscriber_id: str | None = None,
        filters: list[MessageFilter] | None = None,
        max_retries: int | None = None,
        retry_delay_s: float | None = None,
    ) -> str:
        """
        Subscribe to messages matching *topic_pattern*.

        Parameters
        ----------
        topic_pattern:
            A dot-delimited topic string.  Supports ``*`` (single segment) and
            ``**`` (any depth) wildcards.
        handler:
            Async callable invoked with each matching message.
        subscriber_id:
            Optional stable identifier.  Auto-generated if omitted.
        filters:
            Optional predicates; a message must pass *all* to be delivered.
        max_retries:
            Override the bus-level retry limit for this subscriber.
        retry_delay_s:
            Override the bus-level retry delay for this subscriber.

        Returns
        -------
        The subscriber ID (useful for ``unsubscribe``).
        """
        sub_id = subscriber_id or str(uuid.uuid4())

        if sub_id in self._subscribers:
            raise ValueError(f"Subscriber '{sub_id}' already exists")

        sub = _Subscriber(
            subscriber_id=sub_id,
            topic_pattern=topic_pattern,
            handler=handler,
            filters=filters or [],
            max_retries=max_retries if max_retries is not None else self._max_retries,
            retry_delay_s=(
                retry_delay_s if retry_delay_s is not None else self._retry_delay_s
            ),
        )
        self._subscribers[sub_id] = sub
        self._topic_index[topic_pattern].append(sub_id)

        # Create retry queue + worker
        self._retry_queues[sub_id] = asyncio.Queue()
        self._retry_tasks[sub_id] = asyncio.create_task(
            self._retry_worker(sub_id), name=f"bus-retry-{sub_id[:8]}"
        )

        logger.info(
            "Subscribed '%s' to pattern '%s'", sub_id, topic_pattern,
        )
        return sub_id

    def unsubscribe(self, subscriber_id: str) -> None:
        """
        Remove a subscriber and cancel its retry worker.

        Raises ``KeyError`` if the subscriber does not exist.
        """
        sub = self._subscribers.pop(subscriber_id, None)
        if sub is None:
            raise KeyError(f"Subscriber '{subscriber_id}' not found")

        # Remove from topic index
        self._topic_index[sub.topic_pattern] = [
            sid
            for sid in self._topic_index[sub.topic_pattern]
            if sid != subscriber_id
        ]

        # Cancel retry worker
        task = self._retry_tasks.pop(subscriber_id, None)
        if task and not task.done():
            task.cancel()
        self._retry_queues.pop(subscriber_id, None)

        logger.info("Unsubscribed '%s'", subscriber_id)

    # -- Publishing ---------------------------------------------------------

    async def publish(
        self,
        topic: str,
        message: AgentMessage,
        *,
        timeout_s: float | None = 30.0,
    ) -> int:
        """
        Publish *message* to *topic*.

        Returns the number of subscribers that accepted the message for
        delivery.  Messages that fail after retries land in the DLQ.

        Parameters
        ----------
        topic:
            Hierarchical topic string (no wildcards — this is the concrete
            topic the message is addressed to).
        message:
            The ``AgentMessage`` to deliver.
        timeout_s:
            Maximum seconds to wait for each handler invocation before
            treating it as a failure.
        """
        if self._shutdown:
            raise RuntimeError("MessageBus is shut down")

        self._published_count += 1
        matched_subs = self._match_subscribers(topic)
        accepted = 0

        async with self._publish_lock:
            for sub in matched_subs:
                if not self._apply_filters(sub.filters, message):
                    logger.debug(
                        "Message %s filtered out for subscriber %s",
                        message.message_id,
                        sub.subscriber_id,
                    )
                    continue

                attempt = DeliveryAttempt(
                    timestamp=datetime.now(timezone.utc), success=False,
                )
                try:
                    await asyncio.wait_for(
                        sub.handler(message), timeout=timeout_s,
                    )
                    attempt.success = True
                    self._delivered_count += 1
                    accepted += 1
                    logger.debug(
                        "Delivered message %s to '%s'",
                        message.message_id,
                        sub.subscriber_id,
                    )
                except Exception as exc:
                    attempt.error = f"{type(exc).__name__}: {exc}"
                    logger.warning(
                        "Delivery failed for '%s' (attempt 1/%d): %s",
                        sub.subscriber_id,
                        sub.max_retries,
                        attempt.error,
                    )
                    # Enqueue for retry
                    await self._enqueue_retry(
                        sub=sub,
                        topic=topic,
                        message=message,
                        last_error=attempt.error,
                    )

        return accepted

    async def publish_many(
        self,
        topic_messages: list[tuple[str, AgentMessage]],
        *,
        timeout_s: float | None = 30.0,
    ) -> dict[str, int]:
        """
        Publish multiple messages in order.

        Returns a mapping of ``{topic: accepted_count}``.
        """
        results: dict[str, int] = {}
        for topic, message in topic_messages:
            accepted = await self.publish(topic, message, timeout_s=timeout_s)
            results[topic] = results.get(topic, 0) + accepted
        return results

    # -- Filtering ----------------------------------------------------------

    @staticmethod
    def _apply_filters(
        filters: list[MessageFilter],
        message: AgentMessage,
    ) -> bool:
        """Return ``True`` if *message* passes every filter."""
        return all(f(message) for f in filters)

    # -- Topic matching -----------------------------------------------------

    def _match_subscribers(self, topic: str) -> list[_Subscriber]:
        """Return subscribers whose pattern matches *topic*."""
        matched: list[_Subscriber] = []
        seen: set[str] = set()
        for pattern, sub_ids in self._topic_index.items():
            if self._topic_matches(pattern, topic):
                for sid in sub_ids:
                    if sid not in seen:
                        seen.add(sid)
                        matched.append(self._subscribers[sid])
        return matched

    @staticmethod
    def _topic_matches(pattern: str, topic: str) -> bool:
        """
        Match a topic pattern against a concrete topic.

        Supports:
        * ``*``  — matches any single segment.
        * ``**`` — matches zero or more segments.
        """
        if pattern == DEEP_WILDCARD:
            return True

        pattern_parts = pattern.split(".")
        topic_parts = topic.split(".")

        p_idx, t_idx = 0, 0
        while p_idx < len(pattern_parts) and t_idx < len(topic_parts):
            if pattern_parts[p_idx] == DEEP_WILDCARD:
                # Match rest greedily
                if p_idx == len(pattern_parts) - 1:
                    return True
                # Try matching remaining pattern at each subsequent position
                for start in range(t_idx, len(topic_parts)):
                    if MessageBus._topic_matches(
                        ".".join(pattern_parts[p_idx + 1 :]),
                        ".".join(topic_parts[start:]),
                    ):
                        return True
                return False
            elif pattern_parts[p_idx] == WILDCARD:
                p_idx += 1
                t_idx += 1
            elif pattern_parts[p_idx] == topic_parts[t_idx]:
                p_idx += 1
                t_idx += 1
            else:
                return False

        return p_idx == len(pattern_parts) and t_idx == len(topic_parts)

    # -- Retry & Dead Letter ------------------------------------------------

    async def _enqueue_retry(
        self,
        sub: _Subscriber,
        topic: str,
        message: AgentMessage,
        last_error: str,
    ) -> None:
        """Push a failed delivery into the subscriber's retry queue."""
        pending = _PendingDelivery(
            message=message,
            topic=topic,
            remaining_retries=sub.max_retries - 1,
            last_error=last_error,
        )
        await self._retry_queues[sub.subscriber_id].put(pending)

    async def _retry_worker(self, subscriber_id: str) -> None:
        """Background worker that processes retries for one subscriber."""
        queue = self._retry_queues[subscriber_id]
        while True:
            try:
                pending: _PendingDelivery = await queue.get()
            except asyncio.CancelledError:
                break

            sub = self._subscribers.get(subscriber_id)
            if sub is None:
                break

            # Respect retry delay
            await asyncio.sleep(sub.retry_delay_s)

            attempt = DeliveryAttempt(
                timestamp=datetime.now(timezone.utc), success=False,
            )
            try:
                await sub.handler(pending.message)
                attempt.success = True
                self._delivered_count += 1
                logger.info(
                    "Retry delivered message %s to '%s'",
                    pending.message.message_id,
                    subscriber_id,
                )
            except Exception as exc:
                attempt.error = f"{type(exc).__name__}: {exc}"
                pending.remaining_retries -= 1
                pending.last_error = attempt.error

                if pending.remaining_retries > 0:
                    logger.warning(
                        "Re-enqueuing message %s for '%s' (%d retries left)",
                        pending.message.message_id,
                        subscriber_id,
                        pending.remaining_retries,
                    )
                    await queue.put(pending)
                else:
                    logger.error(
                        "Message %s permanently failed for '%s': %s",
                        pending.message.message_id,
                        subscriber_id,
                        attempt.error,
                    )
                    self._dead_letter(
                        pending.message,
                        pending.topic,
                        subscriber_id,
                        pending.last_error,
                    )

    def _dead_letter(
        self,
        message: AgentMessage,
        topic: str,
        subscriber_id: str,
        last_error: str,
    ) -> None:
        """Move a message into the dead letter queue."""
        self._failed_count += 1
        dl = DeadLetter(
            message=message,
            topic=topic,
            subscriber_id=subscriber_id,
            last_error=last_error,
        )
        self._dead_letters.append(dl)
        # Trim if over capacity
        if len(self._dead_letters) > self._dead_letter_capacity:
            self._dead_letters = self._dead_letters[-self._dead_letter_capacity :]

    def get_dead_letters(
        self,
        *,
        subscriber_id: str | None = None,
        topic_pattern: str | None = None,
        limit: int = 100,
    ) -> list[DeadLetter]:
        """
        Query the dead letter queue with optional filters.

        Parameters
        ----------
        subscriber_id:
            Only return DLs for this subscriber.
        topic_pattern:
            Only return DLs whose topic matches this glob.
        limit:
            Maximum number of results.
        """
        results: list[DeadLetter] = []
        for dl in reversed(self._dead_letters):
            if subscriber_id and dl.subscriber_id != subscriber_id:
                continue
            if topic_pattern and not fnmatch.fnmatch(dl.topic, topic_pattern):
                continue
            results.append(dl)
            if len(results) >= limit:
                break
        return results

    def requeue_dead_letter(self, index: int) -> AgentMessage | None:
        """
        Remove and return the message at *index* in the DLQ for manual
        re-processing.  Returns ``None`` if *index* is out of bounds.
        """
        if 0 <= index < len(self._dead_letters):
            dl = self._dead_letters.pop(index)
            return dl.message
        return None

    def clear_dead_letters(self) -> int:
        """Flush the dead letter queue.  Returns the count of cleared items."""
        count = len(self._dead_letters)
        self._dead_letters.clear()
        return count

    # -- Lifecycle ----------------------------------------------------------

    async def shutdown(self) -> None:
        """Gracefully stop all retry workers and flush pending state."""
        self._shutdown = True
        for task in self._retry_tasks.values():
            if not task.done():
                task.cancel()
        await asyncio.gather(
            *self._retry_tasks.values(), return_exceptions=True
        )
        self._retry_tasks.clear()
        self._retry_queues.clear()
        logger.info("MessageBus shut down")

    # -- Stats --------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return a snapshot of bus-level statistics."""
        return {
            "published": self._published_count,
            "delivered": self._delivered_count,
            "failed": self._failed_count,
            "subscribers": len(self._subscribers),
            "dead_letters": len(self._dead_letters),
        }

    def __repr__(self) -> str:
        return (
            f"MessageBus(subscribers={len(self._subscribers)}, "
            f"published={self._published_count}, "
            f"dlq={len(self._dead_letters)})"
        )
