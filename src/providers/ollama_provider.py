"""Local Ollama provider — generate, chat, embeddings."""

from __future__ import annotations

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

_DEFAULT_BASE = "http://localhost:11434"


class OllamaProvider(BaseProvider):
    """Async Ollama client using ``httpx``.

    Talks to a local (or remote) Ollama server.  Supports the
    ``/api/generate``, ``/api/chat``, and ``/api/embed`` endpoints.
    """

    provider_name = "ollama"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        timeout: float = 300.0,
    ) -> None:
        super().__init__(
            api_key=api_key,
            base_url=base_url or os.getenv("OLLAMA_HOST", _DEFAULT_BASE),
            rate_limit=rate_limit,
            retry=retry,
            timeout=timeout,
        )
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    def _raise_for_status(self, resp: httpx.Response) -> None:
        if resp.is_success:
            return
        raise ProviderError(
            f"Ollama error {resp.status_code}: {resp.text}",
            self.provider_name,
            status_code=resp.status_code,
        )

    @staticmethod
    def _messages_to_dicts(messages: list[Message]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for m in messages:
            d: dict[str, Any] = {"role": m.role, "content": m.content or ""}
            if m.tool_calls:
                d["tool_calls"] = m.tool_calls
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # generate()
    # ------------------------------------------------------------------

    async def generate(
        self,
        messages: list[Message],
        *,
        model: str = "llama3",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate a chat completion via Ollama ``/api/chat``."""

        async def _do() -> GenerationResult:
            t0 = time.perf_counter()
            payload: dict[str, Any] = {
                "model": model,
                "messages": self._messages_to_dicts(messages),
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens, **kwargs},
            }
            if tools:
                payload["tools"] = [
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

            client = await self._get_client()
            resp = await client.post(f"{self.base_url}/api/chat", json=payload)
            self._raise_for_status(resp)
            data = resp.json()
            latency = (time.perf_counter() - t0) * 1000

            msg = data.get("message", {})
            tool_calls: list[dict[str, Any]] | None = None
            if msg.get("tool_calls"):
                tool_calls = []
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    tool_calls.append({
                        "id": fn.get("name", ""),
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": fn.get("arguments", {}),
                        },
                    })

            usage: dict[str, int] | None = None
            if data.get("prompt_eval_count") is not None or data.get("eval_count") is not None:
                usage = {
                    "prompt_tokens": data.get("prompt_eval_count", 0),
                    "completion_tokens": data.get("eval_count", 0),
                    "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
                }

            return GenerationResult(
                content=msg.get("content", ""),
                model=data.get("model", model),
                provider=self.provider_name,
                finish_reason="stop" if data.get("done") else None,
                tool_calls=tool_calls,
                usage=usage,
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
        model: str = "llama3",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a chat completion via Ollama ``/api/chat``."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": self._messages_to_dicts(messages),
            "stream": True,
            "options": {"temperature": temperature, "num_predict": max_tokens, **kwargs},
        }
        if tools:
            payload["tools"] = [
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

        await self._rate_limiter.acquire()
        try:
            client = await self._get_client()
            async with client.stream(
                "POST",
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            ) as resp:
                self._raise_for_status(resp)
                import json

                async for line in resp.aiter_lines():
                    if not line.strip():
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    msg = chunk.get("message", {})
                    text = msg.get("content")
                    if text:
                        yield text
                    if chunk.get("done"):
                        break
        finally:
            self._rate_limiter.release()

    # ------------------------------------------------------------------
    # embed()
    # ------------------------------------------------------------------

    async def embed(
        self,
        texts: list[str],
        *,
        model: str = "nomic-embed-text",
        **kwargs: Any,
    ) -> EmbeddingResult:
        """Create embeddings via Ollama ``/api/embed``."""

        async def _do() -> EmbeddingResult:
            client = await self._get_client()
            resp = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": texts, **kwargs},
            )
            self._raise_for_status(resp)
            data = resp.json()
            embeddings = data.get("embeddings", [])
            # Ollama returns a flat list for a single text
            if embeddings and isinstance(embeddings[0], (int, float)):
                embeddings = [embeddings]
            usage: dict[str, int] | None = None
            if data.get("prompt_eval_count") is not None:
                usage = {"prompt_tokens": data["prompt_eval_count"], "total_tokens": data["prompt_eval_count"]}
            return EmbeddingResult(
                embeddings=embeddings,
                model=data.get("model", model),
                provider=self.provider_name,
                usage=usage,
                raw=data,
            )

        return await self._retry_with_backoff(_do)
