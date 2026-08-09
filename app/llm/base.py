"""LLM provider abstraction.

Every concrete provider (OpenAI, Gemini, Anthropic, Mock) implements the same
narrow interface so the rest of the system never depends on a specific
vendor SDK. This is what lets Task 1 / Task 2 pipelines, and the eval
harness, swap providers via a single environment variable.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field


class LLMError(Exception):
    """Raised when a provider fails after exhausting retries."""


class LLMTruncationError(LLMError):
    """Raised when a provider's response was cut off by the token budget
    (e.g. Gemini's `finishReason == "MAX_TOKENS"`) even after the
    automatic budget-doubling retry in `generate()`. Distinct from a
    generic `LLMError` so callers/logs can tell "the model ran out of
    room" apart from "the network/provider failed".
    """


@dataclass
class LLMResponse:
    text: str
    model_name: str
    tokens_used: int
    latency_ms: float
    finish_reason: str | None = None
    raw: dict = field(default_factory=dict)


class LLMProvider(abc.ABC):
    """Common interface all LLM backends must implement."""

    name: str = "base"

    @abc.abstractmethod
    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        seed: int | None = 7,
        context: dict | None = None,
    ) -> LLMResponse:
        """Generate a completion. Must raise LLMError on unrecoverable failure.

        `context` carries the structured inputs (ticket fields, retrieved KB
        chunks, account data, ...) that were used to build `user_prompt`.
        Real providers ignore it — the prompt text is authoritative. The
        offline MockProvider uses it to synthesize a deterministic,
        schema-valid response without any network access, which is what
        keeps `pytest` / the eval harness / local demos runnable with zero
        API keys.
        """
        raise NotImplementedError
