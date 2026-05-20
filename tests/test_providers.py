"""Tests for provider interface, rate limiting, and retry logic."""

from __future__ import annotations

import asyncio
import sys
import os
from unittest.mock import AsyncMock

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.providers.base_provider import (
    BaseProvider,
    EmbeddingResult,
    GenerationResult,
    Message,
    ProviderError,
    RateLimitConfig,
    RateLimiter,
    RateLimitError,
    RetryConfig,
    ToolDefinition,
)


# ---------------------------------------------------------------------------
# Concrete test provider
# ---------------------------------------------------------------------------


class MockProvider(BaseProvider):
    """Concrete provider for testing retry / rate-limit logic."""

    provider_name = "mock"

    def __init__(self, responses: list = None, errors: list = None, **kwargs):
        super().__init__(**kwargs)
        self._responses = responses or []
        self._errors = errors or []
        self._call_count = 0
        self._success_idx = 0

    async def generate(self, messages, *, model, **kwargs):
        if self._call_count < len(self._errors) and self._errors[self._call_count]:
            err = self._errors[self._call_count]
            self._call_count += 1
            raise err
        # Use _success_idx to track which response to return (after errors)
        if self._success_idx < len(self._responses):
            resp = self._responses[self._success_idx]
        else:
            resp = GenerationResult(
                content="default", model=model, provider=self.provider_name,
            )
        self._call_count += 1
        self._success_idx += 1
        return resp

    async def stream(self, messages, *, model, **kwargs):
        yield "chunk"

    async def embed(self, texts, *, model, **kwargs):
        return EmbeddingResult(
            embeddings=[[0.1] * 3 for _ in texts],
            model=model,
            provider=self.provider_name,
        )


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_rate_limiter_basic():
    """RateLimiter allows requests up to the configured limit."""
    config = RateLimitConfig(requests_per_minute=10, max_concurrent=5)
    limiter = RateLimiter(config)

    await limiter.acquire()
    limiter.release()

    # Should not raise or block
    await limiter.acquire()
    limiter.release()


@pytest.mark.asyncio
async def test_rate_limiter_concurrency():
    """RateLimiter enforces max_concurrent via semaphore."""
    config = RateLimitConfig(max_concurrent=2, requests_per_minute=1000)
    limiter = RateLimiter(config)

    # Acquire 2 slots
    await limiter.acquire()
    await limiter.acquire()

    # Third should block — test with timeout
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(limiter.acquire(), timeout=0.1)

    limiter.release()
    limiter.release()


# ---------------------------------------------------------------------------
# Retry logic
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_retry_succeeds_after_transient_failure():
    """_retry_with_backoff retries on retryable status codes and succeeds."""
    provider = MockProvider(
        errors=[
            ProviderError("rate limited", provider="mock", status_code=429),
        ],
        responses=[
            GenerationResult(content="ok", model="m", provider="mock"),
        ],
        retry=RetryConfig(max_retries=2, base_delay=0.01),
    )

    result = await provider._retry_with_backoff(
        lambda: provider.generate([Message(role="user", content="hi")], model="m")
    )
    assert result.content == "ok"
    assert provider._call_count == 2


@pytest.mark.asyncio
async def test_retry_raises_on_non_retryable_error():
    """Non-retryable errors are raised immediately without retry."""
    provider = MockProvider(
        errors=[
            ProviderError("auth failed", provider="mock", status_code=401),
        ],
        retry=RetryConfig(max_retries=3, base_delay=0.01),
    )

    with pytest.raises(ProviderError, match="auth failed"):
        await provider._retry_with_backoff(
            lambda: provider.generate([Message(role="user", content="hi")], model="m")
        )
    assert provider._call_count == 1  # no retry


@pytest.mark.asyncio
async def test_retry_exhaustion():
    """After exhausting all retries, the last error is raised."""
    provider = MockProvider(
        errors=[
            ProviderError("server error", provider="mock", status_code=500),
            ProviderError("server error", provider="mock", status_code=500),
            ProviderError("server error", provider="mock", status_code=500),
            ProviderError("server error", provider="mock", status_code=500),
        ],
        retry=RetryConfig(max_retries=2, base_delay=0.01),
    )

    with pytest.raises(ProviderError, match="server error"):
        await provider._retry_with_backoff(
            lambda: provider.generate([Message(role="user", content="hi")], model="m")
        )
    # 1 initial + 2 retries = 3 calls
    assert provider._call_count == 3


@pytest.mark.asyncio
async def test_embed_returns_embeddings():
    """embed() returns an EmbeddingResult with correct dimensions."""
    provider = MockProvider()
    result = await provider.embed(["hello", "world"], model="embed-model")

    assert isinstance(result, EmbeddingResult)
    assert len(result.embeddings) == 2
    assert len(result.embeddings[0]) == 3
    assert result.model == "embed-model"


@pytest.mark.asyncio
async def test_stream_yields_chunks():
    """stream() yields text chunks."""
    provider = MockProvider()
    chunks = []
    async for chunk in provider.stream([Message(role="user", content="hi")], model="m"):
        chunks.append(chunk)
    assert chunks == ["chunk"]
