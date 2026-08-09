"""Pydantic schemas for Task 2 — TAM Account Health Summariser."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class RiskSignal(BaseModel):
    """A single flagged risk, always grounded in a direct quote."""

    signal: str = Field(..., description="Short label for the risk, e.g. 'Champion departure'")
    evidence_quote: str = Field(
        ..., description="Verbatim quote from a ticket or escalation note supporting the claim"
    )
    source: str = Field(..., description="Where the quote came from, e.g. 'TKT-10042' or 'escalation_notes'")
    severity: str = Field(..., description="low | medium | high")


class AccountSummaryOutput(BaseModel):
    """Structured, deterministic account brief for a TAM."""

    account_id: str
    company: str
    executive_summary: str
    open_risks: list[RiskSignal] = Field(default_factory=list)
    escalation_signals: list[RiskSignal] = Field(default_factory=list)
    churn_indicators: list[RiskSignal] = Field(default_factory=list)
    talking_points: list[str] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    tickets_considered: int
    window_days: int = 90

    # Observability metadata
    prompt_version: str
    model_name: str
    latency_ms: float
    tokens_used: int
    temperature: float
