"""Resolve the active LLMProvider from Settings."""
from __future__ import annotations

from app.config.settings import Settings
from app.llm.base import LLMProvider
from app.llm.providers import AnthropicProvider, GeminiProvider, MockProvider, OpenAIProvider
from app.utils.logging import get_logger

logger = get_logger(__name__)


def get_llm_provider(settings: Settings, *, force_mock: bool = False) -> LLMProvider:
    """Resolve the configured LLMProvider.

    `force_mock=True` is used by the test suite and eval harness so they
    never depend on network access or a real key, regardless of what a
    developer has set in their local .env for interactive use.

    If a non-mock provider is selected but its API key is missing, we log a
    clear warning and gracefully degrade to MockProvider rather than
    crashing the whole app — Gemini is the intended default, but a
    fresh `pip install -r requirements.txt && python main.py` should still
    run end-to-end before a key is added.
    """
    if force_mock:
        return MockProvider()

    provider = settings.llm_provider

    if provider == "gemini":
        if not settings.gemini_api_key:
            logger.warning("missing_api_key", provider="gemini", fallback="mock")
            return MockProvider()
        return GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    if provider == "openai":
        if not settings.openai_api_key:
            logger.warning("missing_api_key", provider="openai", fallback="mock")
            return MockProvider()
        return OpenAIProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    if provider == "anthropic":
        if not settings.anthropic_api_key:
            logger.warning("missing_api_key", provider="anthropic", fallback="mock")
            return MockProvider()
        return AnthropicProvider(
            api_key=settings.anthropic_api_key,
            model=settings.anthropic_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    return MockProvider()
