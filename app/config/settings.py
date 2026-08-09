"""
Centralized application configuration.

All runtime configuration is sourced from environment variables (via .env in
local dev). Nothing here should ever contain a real secret — see
.env.example for the variables an operator must supply.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application-wide settings, loaded from environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM provider -----------------------------------------------------
    # Gemini is the default production provider for this system — set
    # GEMINI_API_KEY to run it live. "mock" is a fully offline, deterministic
    # stand-in used automatically by pytest and the eval harness (so CI and
    # local grading never require a key or network access), and is also a
    # safe fallback for a first `python main.py` run before a key is added.
    llm_provider: Literal["mock", "gemini", "openai", "anthropic"] = Field(
        default="gemini", alias="LLM_PROVIDER"
    )
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_model: str = Field(default="gpt-4o", alias="OPENAI_MODEL")

    gemini_api_key: str | None = Field(default=None, alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash", alias="GEMINI_MODEL")

    anthropic_api_key: str | None = Field(default=None, alias="ANTHROPIC_API_KEY")
    anthropic_model: str = Field(default="claude-sonnet-4-6", alias="ANTHROPIC_MODEL")

    llm_temperature_triage: float = Field(default=0.2, alias="LLM_TEMPERATURE_TRIAGE")
    llm_temperature_summary: float = Field(default=0.0, alias="LLM_TEMPERATURE_SUMMARY")
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES")
    llm_timeout_seconds: float = Field(default=30.0, alias="LLM_TIMEOUT_SECONDS")
    # Output token budgets. Summaries need noticeably more room than triage:
    # they can include several risk/escalation/churn items, each carrying a
    # verbatim quote, on top of the executive summary and action lists. Too
    # low a budget here is exactly what causes truncated, unparseable JSON
    # (see design_note.md -> Failure Modes) — `generate()` will also retry
    # once with a doubled budget automatically if this still isn't enough.
    llm_max_tokens_triage: int = Field(default=1500, alias="LLM_MAX_TOKENS_TRIAGE")
    llm_max_tokens_summary: int = Field(default=3000, alias="LLM_MAX_TOKENS_SUMMARY")

    # --- Retrieval ----------------------------------------------------------
    retrieval_top_k: int = Field(default=3, alias="RETRIEVAL_TOP_K")
    retrieval_min_score: float = Field(default=0.13, alias="RETRIEVAL_MIN_SCORE")
    # Embedding backend for the Chroma vector store: "gemini" (real semantic
    # embeddings, requires GEMINI_API_KEY) or "hashing" (fully offline,
    # deterministic — used automatically by pytest/eval, and as a graceful
    # fallback if no Gemini key is configured).
    embedding_provider: Literal["gemini", "hashing"] = Field(default="gemini", alias="EMBEDDING_PROVIDER")
    gemini_embedding_model: str = Field(default="gemini-embedding-001", alias="GEMINI_EMBEDDING_MODEL")
    embedding_dims: int = Field(default=768, alias="EMBEDDING_DIMS")

    # --- Data paths -----------------------------------------------------
    tickets_path: Path = Field(default=PROJECT_ROOT / "data" / "tickets.json")
    accounts_path: Path = Field(default=PROJECT_ROOT / "data" / "accounts.json")
    kb_dir: Path = Field(default=PROJECT_ROOT / "knowledge-base")
    prompts_dir: Path = Field(default=PROJECT_ROOT / "app" / "prompts")

    # --- Caching ----------------------------------------------------------
    enable_cache: bool = Field(default=True, alias="ENABLE_CACHE")
    cache_dir: Path = Field(default=PROJECT_ROOT / ".cache")

    # --- Logging ------------------------------------------------------------
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings singleton (env is read once per process)."""
    return Settings()
