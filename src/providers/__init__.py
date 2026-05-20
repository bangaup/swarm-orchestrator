"""SwarmAgent LLM provider integrations.

Available providers:

* :class:`OpenAIProvider` — OpenAI GPT models (chat, embeddings, tool calling)
* :class:`AnthropicProvider` — Anthropic Claude models (messages, tool use)
* :class:`OllamaProvider` — Local Ollama models (generate, chat, embeddings)

Base types:

* :class:`BaseProvider` — abstract base class all providers inherit from
* :class:`Message` — chat message dataclass
* :class:`ToolDefinition` — tool / function schema
* :class:`GenerationResult` — result of a generate / chat call
* :class:`EmbeddingResult` — result of an embed call
* :class:`RateLimitConfig` / :class:`RetryConfig` — tuning knobs
"""

from .anthropic_provider import AnthropicProvider
from .base_provider import (
    BaseProvider,
    EmbeddingResult,
    GenerationResult,
    Message,
    ProviderError,
    RateLimitConfig,
    RateLimitError,
    RateLimiter,
    RetryConfig,
    ToolDefinition,
)
from .ollama_provider import OllamaProvider
from .openai_provider import OpenAIProvider

__all__ = [
    # Base
    "BaseProvider",
    "Message",
    "ToolDefinition",
    "GenerationResult",
    "EmbeddingResult",
    "RateLimitConfig",
    "RetryConfig",
    "RateLimiter",
    "ProviderError",
    "RateLimitError",
    # Providers
    "OpenAIProvider",
    "AnthropicProvider",
    "OllamaProvider",
]
