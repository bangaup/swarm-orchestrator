"""OpenAI API provider — chat completions, embeddings, function calling, streaming."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, AsyncIterator

import httpx

from .base_provider import (
    BaseProvider,
    EmbeddingResult,
    GenerationResult,
    Message,
    ProviderError,
    RateLimitConfig,
    RetryConfig,
    ToolDefinition,
)

logger = logging.getLogger(__name__)

_DEFAULT_BASE = "https://api.openai.com/v1"


class OpenAIProvider(BaseProvider):
    """Async OpenAI API client using ``httpx``.

    Supports chat completions (with function / tool calling), embeddings,
    and server-sent-event streaming.
    """

    provider_name = "openai"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        organization: str | None = None,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            api_key=api_key or os.getenv("OPENAI_API_KEY"),
            base_url=base_url or _DEFAULT_BASE,
            rate_limit=rate_limit,
            retry=retry,
            timeout=timeout,
        )
        if not self.api_key:
            raise ValueError("OpenAI API key is required (set OPENAI_API_KEY or pass api_key).")
        self._organization = organization or os.getenv("OPENAI_ORG_ID")
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self._organization:
            headers["OpenAI-Organization"] = self._organization
        return headers

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Message / tool helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _messages_to_dicts(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            d: dict[str, Any] = {"role": m.role}
            if m.content is not None:
                d["content"] = m.content
            if m.name:
                d["name"] = m.name
            if m.tool_call_id:
                d["tool_call_id"] = m.tool_call_id
            if m.tool_calls:
                d["tool_calls"] = m.tool_calls
            out.append(d)
        return out

    @staticmethod
    def _tools_to_dicts(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in tools
        ]

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.is_success:
            return
        body = resp.text
        try:
            err = resp.json()
            msg = err.get("error", {}).get("message", body)
        except Exception:
            msg = body
        raise ProviderError(
            f"OpenAI API error {resp.status_code}: {msg}",
            self.provider_name,
            status_code=resp.status_code,
        )

    # ------------------------------------------------------------------
    # generate()
    # ------------------------------------------------------------------

    async def generate(
        self,
        messages: list[Message],
        *,
        model: str = "gpt-4o",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        response_format: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate a chat completion (non-streaming)."""

        async def _do() -> GenerationResult:
            t0 = time.perf_counter()
            payload: dict[str, Any] = {
                "model": model,
                "messages": self._messages_to_dicts(messages),
                "max_tokens": max_tokens,
                "temperature": temperature,
                **kwargs,
            }
            if tools:
                payload["tools"] = self._tools_to_dicts(tools)
            if response_format:
                payload["response_format"] = response_format

            client = await self._get_client()
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            self._raise_for_status(resp)
            data = resp.json()
            choice = data["choices"][0]
            msg = choice["message"]
            latency = (time.perf_counter() - t0) * 1000
            return GenerationResult(
                content=msg.get("content") or "",
                model=data.get("model", model),
                provider=self.provider_name,
                finish_reason=choice.get("finish_reason"),
                tool_calls=msg.get("tool_calls"),
                usage=data.get("usage"),
                latency_ms=latency,
                raw=data,
            )

        return await self._retry_with_backoff(_do)

    # ------------------------------------------------------------------
    # stream()
    # ------------------------------------------------------------------

    async def stream(
        self,
        messages: list[Message],
        *,
        model: str = "gpt-4o",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a chat completion via server-sent events."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages_to_dicts(messages),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            **kwargs,
        }
        if tools:
            payload["tools"] = self._tools_to_dicts(tools)

        await self._rate_limiter.acquire()
        try:
            client = await self._get_client()
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            ) as resp:
                self._raise_for_status(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0].get("delta", {})
                        text = delta.get("content")
                        if text:
                            yield text
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue
        finally:
            self._rate_limiter.release()

    # ------------------------------------------------------------------
    # embed()
    # ------------------------------------------------------------------

    async def embed(
        self,
        texts: list[str],
        *,
        model: str = "text-embedding-3-small",
        **kwargs: Any,
    ) -> EmbeddingResult:
        """Create embeddings for the given texts."""

        async def _do() -> EmbeddingResult:
            client = await self._get_client()
            resp = await client.post(
                f"{self.base_url}/embeddings",
                headers=self._headers(),
                json={"model": model, "input": texts, **kwargs},
            )
            self._raise_for_status(resp)
            data = resp.json()
            embeddings = [item["embedding"] for item in data["data"]]
            return EmbeddingResult(
                embeddings=embeddings,
                model=data.get("model", model),
                provider=self.provider_name,
                usage=data.get("usage"),
                raw=data,
            )

        return await self._retry_with_backoff(_do)
