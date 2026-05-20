"""Anthropic Claude API provider — messages, streaming, tool use."""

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

_DEFAULT_BASE = "https://api.anthropic.com"
_API_VERSION = "2023-06-01"


class AnthropicProvider(BaseProvider):
    """Async Anthropic Claude API client using ``httpx``.

    Supports the Messages API (including streaming and tool use).
    Embeddings are not natively supported by the Anthropic API;
    calling ``embed`` will raise ``NotImplementedError``.
    """

    provider_name = "anthropic"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        rate_limit: RateLimitConfig | None = None,
        retry: RetryConfig | None = None,
        timeout: float = 120.0,
    ) -> None:
        super().__init__(
            api_key=api_key or os.getenv("ANTHROPIC_API_KEY"),
            base_url=base_url or _DEFAULT_BASE,
            rate_limit=rate_limit,
            retry=retry,
            timeout=timeout,
        )
        if not self.api_key:
            raise ValueError("Anthropic API key is required (set ANTHROPIC_API_KEY or pass api_key).")
        self._client: httpx.AsyncClient | None = None

    # ------------------------------------------------------------------
    # HTTP helpers
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.api_key,  # type: ignore[arg-type]
            "anthropic-version": _API_VERSION,
            "Content-Type": "application/json",
        }

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Message translation
    # ------------------------------------------------------------------

    @staticmethod
    def _split_system(messages: list[Message]) -> tuple[str | None, list[dict[str, Any]]]:
        """Extract the system prompt and return (system, user/assistant messages)."""
        system: str | None = None
        rest: list[dict[str, Any]] = []
        for m in messages:
            if m.role == "system":
                system = m.content if isinstance(m.content, str) else str(m.content)
            else:
                d: dict[str, Any] = {"role": m.role, "content": m.content or ""}
                if m.tool_call_id:
                    # Tool result message
                    d = {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.tool_call_id,
                                "content": m.content or "",
                            }
                        ],
                    }
                elif m.tool_calls:
                    # Assistant message with tool_use blocks
                    content_blocks: list[dict[str, Any]] = []
                    if m.content:
                        content_blocks.append({"type": "text", "text": m.content})
                    for tc in m.tool_calls:
                        fn = tc.get("function", {})
                        content_blocks.append({
                            "type": "tool_use",
                            "id": tc.get("id", ""),
                            "name": fn.get("name", ""),
                            "input": json.loads(fn.get("arguments", "{}")) if isinstance(fn.get("arguments"), str) else fn.get("arguments", {}),
                        })
                    d = {"role": "assistant", "content": content_blocks}
                rest.append(d)
        return system, rest

    @staticmethod
    def _tools_to_dicts(tools: list[ToolDefinition]) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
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
            f"Anthropic API error {resp.status_code}: {msg}",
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
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> GenerationResult:
        """Generate a Messages API response (non-streaming)."""

        async def _do() -> GenerationResult:
            t0 = time.perf_counter()
            system, msg_dicts = self._split_system(messages)
            payload: dict[str, Any] = {
                "model": model,
                "messages": msg_dicts,
                "max_tokens": max_tokens,
                "temperature": temperature,
                **kwargs,
            }
            if system:
                payload["system"] = system
            if tools:
                payload["tools"] = self._tools_to_dicts(tools)

            client = await self._get_client()
            resp = await client.post(
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=payload,
            )
            self._raise_for_status(resp)
            data = resp.json()
            latency = (time.perf_counter() - t0) * 1000

            # Extract text content and tool calls
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for block in data.get("content", []):
                if block.get("type") == "text":
                    text_parts.append(block["text"])
                elif block.get("type") == "tool_use":
                    tool_calls.append({
                        "id": block["id"],
                        "type": "function",
                        "function": {
                            "name": block["name"],
                            "arguments": json.dumps(block["input"]),
                        },
                    })

            usage = data.get("usage")
            usage_dict = None
            if usage:
                usage_dict = {
                    "prompt_tokens": usage.get("input_tokens", 0),
                    "completion_tokens": usage.get("output_tokens", 0),
                    "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0),
                }

            return GenerationResult(
                content="".join(text_parts),
                model=data.get("model", model),
                provider=self.provider_name,
                finish_reason=data.get("stop_reason"),
                tool_calls=tool_calls or None,
                usage=usage_dict,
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
        model: str = "claude-sonnet-4-20250514",
        max_tokens: int = 1024,
        temperature: float = 0.7,
        tools: list[ToolDefinition] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[str]:
        """Stream a Messages API response via server-sent events."""
        system, msg_dicts = self._split_system(messages)
        payload: dict[str, Any] = {
            "model": model,
            "messages": msg_dicts,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            **kwargs,
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = self._tools_to_dicts(tools)

        await self._rate_limiter.acquire()
        try:
            client = await self._get_client()
            async with client.stream(
                "POST",
                f"{self.base_url}/v1/messages",
                headers=self._headers(),
                json=payload,
                timeout=self.timeout,
            ) as resp:
                self._raise_for_status(resp)
                async for line in resp.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    try:
                        event = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta":
                            yield delta.get("text", "")
        finally:
            self._rate_limiter.release()

    # ------------------------------------------------------------------
    # embed()
    # ------------------------------------------------------------------

    async def embed(
        self,
        texts: list[str],
        *,
        model: str = "",
        **kwargs: Any,
    ) -> EmbeddingResult:
        """Anthropic does not provide an embeddings API.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "Anthropic does not offer an embeddings API. "
            "Use OpenAI or another provider for embeddings."
        )
