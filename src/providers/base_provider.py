"""Abstract base class for LLM providers."""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A chat message."""

    role: str  # "system", "user", "assistant", "tool"
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


@dataclass
class ToolDefinition:
    """Definition of a tool the model can call."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass
class GenerationResult:
    """Result from a generation call."""

    content: str
    model: str
    provider: str
    finish_reason: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    usage: dict[str, int] | None = None  # {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


@dataclass
class EmbeddingResult:
    """Result from an embedding call."""

    embeddings: list[list[float]]
    model: str
    provider: str
    usage: dict[str, int] | None = None
    raw: dict[str, Any] | None = None


@dataclass
class RateLimitConfig:
    """Rate limiting configuration."""

    requests_per_minute: int = 60
    tokens_per_minute: int = 100_000
    max_concurrent: int = 10


class RateLimiter:
    """Token-bucket rate limiter for API calls."""

    def __init__(self, config: RateLimitConfig) -> None:
        self._config = config
        self._request_times: list[float] = []
        self._semaphore = asyncio.Semaphore(config.max_concurrent)
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        """Acquire a rate-limit slot, waiting if necessary."""
        await self._semaphore.acquire()
        async with self._lock:
            now = time.monotonic()
            # Purge entries older than 60 s
            cutoff = now - 60.0
            self._request_times = [t for t in self._request_times if t > cutoff]
            if len(self._request_times) >= self._config.requests_per_minute:
                sleep_for = self._request_times[0] + 60.0 - now
                if sleep_for > 0:
                    logger.debug("Rate limiter sleeping %.2f s", sleep_for)
                    await asyncio.sleep(sleep_for)
            self._request_times.append(time.monotonic())

    def release(self) -> None:
        """Release a concurrency slot."""
        self._semaphore.release()


@dataclass
class RetryConfig:
    """Retry configuration."""

    max_retries: int = 3
    base_delay: float = 1.0
    max_delay: float = 30.0
    exponential_base: float = 2.0
    retryable_status_codes: tuple[int, ...] = (429, 500, 502, 503, 504)


class ProviderError(Exception):
    """Base exception for provider errors."""

    def __init__(self, message: str, provider: str, status_code: int | None = None) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code


class RateLimitError(ProviderError):
    """Raised when rate-limited after exhausting retries."""


class BaseProvider(ABC):
    """Abstract base class for LLM providers.

    Subclasses must implement ``generate``, ``stream``, and ``embed``.
    The base class provides rate limiting and automatic retries with
    exponential back-off.
    """

    provider_name: str = "base"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self._rate_limiter = RateLimiter(rate_limit or RateLimitConfig())
        self._retry = retry or RetryConfig()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate a completion (non-streaming).

        Args:
            messages: Conversation messages.
            model: Model identifier.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            tools: Optional tool definitions for function calling.
            **kwargs: Provider-specific parameters.

        Returns:
            A ``GenerationResult`` with the model output.
        """
        ...

    @abstractmethod
    async def stream(
        self,
        messages: list[Message],
        *,
        model: str,
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a completion token by token.

        Args:
            messages: Conversation messages.
            model: Model identifier.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            tools: Optional tool definitions for function calling.
            **kwargs: Provider-specific parameters.

        Yields:
            Text chunks as they arrive.
        """
        ...
        # Make this an async generator for the type checker
        yield ""  # pragma: no cover  # type: ignore[misc]

    @abstractmethod
    async def embed(
        self,
        texts: list[str],
        *,
        model: str,
        **kwargs: Any,
    ) -> EmbeddingResult:
        """Generate embeddings for the given texts.

        Args:
            texts: List of texts to embed.
            model: Embedding model identifier.
            **kwargs: Provider-specific parameters.

        Returns:
            An ``EmbeddingResult`` containing the vectors.
        """
        ...

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------

    async def _retry_with_backoff(self, coro_factory: Any) -> Any:  # noqa: ANN401
        """Execute *coro_factory()* with exponential back-off retries.

        Args:
            coro_factory: A callable returning an awaitable.

        Returns:
            The awaited result.

        Raises:
            ProviderError: After all retries are exhausted.
        """
        last_exc: Exception | None = None
        for attempt in range(self._retry.max_retries + 1):
            try:
                await self._rate_limiter.acquire()
                try:
                    return await coro_factory()
                finally:
                    self._rate_limiter.release()
            except ProviderError as exc:
                last_exc = exc
                if exc.status_code not in self._retry.retryable_status_codes:
                    raise
                delay = min(
                    self._retry.base_delay * (self._retry.exponential_base ** attempt),
                    self._retry.max_delay,
                )
                logger.warning(
                    "%s attempt %d/%d failed (%s), retrying in %.1f s",
                    self.provider_name,
                    attempt + 1,
                    self._retry.max_retries + 1,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except Exception as exc:
                # Wrap unexpected errors
                raise ProviderError(str(exc), self.provider_name) from exc

        raise last_exc  # type: ignore[misc]
