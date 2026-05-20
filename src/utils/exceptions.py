"""Custom exception hierarchy for SwarmAgent orchestration system.

Provides structured exceptions that carry context about where and why
errors occurred, enabling precise error handling at each orchestration layer.
"""

from __future__ import annotations

from typing import Any


class SwarmError(Exception):
    """Base exception for all SwarmAgent errors.

    Attributes:
        message: Human-readable error description.
        context: Arbitrary key-value context attached to the error.
        cause: The original exception that triggered this error, if any.
    """

    def __init__(
        self,
        message: str,
        *,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.message = message
        self.context: dict[str, Any] = context or {}
        self.cause = cause
        super().__init__(message)

    def __repr__(self) -> str:
        ctx = f", context={self.context}" if self.context else ""
        return f"{self.__class__.__name__}({self.message!r}{ctx})"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the error to a JSON-friendly dictionary."""
        return {
            "error_type": self.__class__.__name__,
            "message": self.message,
            "context": self.context,
            "cause": str(self.cause) if self.cause else None,
        }


class AgentError(SwarmError):
    """Raised when an agent encounters an operational failure.

    Attributes:
        agent_id: Identifier of the agent that raised the error.
    """

    def __init__(
        self,
        message: str,
        *,
        agent_id: str | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.agent_id = agent_id
        merged_ctx = {"agent_id": agent_id, **(context or {})}
        super().__init__(message, context=merged_ctx, cause=cause)


class TaskError(SwarmError):
    """Raised when a task fails to execute or complete.

    Attributes:
        task_id: Identifier of the failed task.
        agent_id: Identifier of the agent that was executing the task.
    """

    def __init__(
        self,
        message: str,
        *,
        task_id: str | None = None,
        agent_id: str | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.task_id = task_id
        self.agent_id = agent_id
        merged_ctx = {
            "task_id": task_id,
            "agent_id": agent_id,
            **(context or {}),
        }
        super().__init__(message, context=merged_ctx, cause=cause)


class CommunicationError(SwarmError):
    """Raised on failures in inter-agent or agent-hub communication.

    Attributes:
        sender_id: ID of the sending agent/hub.
        receiver_id: ID of the intended recipient.
        channel: Communication channel that failed (e.g. "message_bus", "rpc").
    """

    def __init__(
        self,
        message: str,
        *,
        sender_id: str | None = None,
        receiver_id: str | None = None,
        channel: str | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.sender_id = sender_id
        self.receiver_id = receiver_id
        self.channel = channel
        merged_ctx = {
            "sender_id": sender_id,
            "receiver_id": receiver_id,
            "channel": channel,
            **(context or {}),
        }
        super().__init__(message, context=merged_ctx, cause=cause)


class ProviderError(SwarmError):
    """Raised when an external AI/LLM provider call fails.

    Attributes:
        provider_name: Name of the provider (e.g. "openai", "anthropic").
        status_code: HTTP status code returned by the provider, if available.
        retry_after: Suggested retry delay in seconds from the provider.
    """

    def __init__(
        self,
        message: str,
        *,
        provider_name: str | None = None,
        status_code: int | None = None,
        retry_after: float | None = None,
        context: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.status_code = status_code
        self.retry_after = retry_after
        merged_ctx = {
            "provider_name": provider_name,
            "status_code": status_code,
            "retry_after": retry_after,
            **(context or {}),
        }
        super().__init__(message, context=merged_ctx, cause=cause)
