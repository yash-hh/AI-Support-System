"""Pydantic schemas for Task 1 — Intelligent Ticket Triage Agent."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class Urgency(str, Enum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"
    P4 = "P4"


class Category(str, Enum):
    BUG = "Bug"
    FEATURE_REQUEST = "Feature Request"
    HOW_TO = "How-To"
    PERFORMANCE = "Performance"
    BILLING = "Billing"
    INTEGRATION = "Integration"
    ONBOARDING = "Onboarding"
    DATA_LOSS = "Data Loss"


class TicketInput(BaseModel):
    """Raw ticket as submitted to the triage pipeline."""

    subject: str = Field(..., min_length=1, description="Ticket subject line")
    body: str = Field(..., min_length=1, description="Full ticket body text")
    company: Optional[str] = Field(default=None)
    account_id: Optional[str] = Field(default=None)
    plan_tier: Optional[str] = Field(default=None)
    channel: Optional[str] = Field(default=None)

    @field_validator("subject", "body")
    @classmethod
    def _strip_and_check(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("must not be blank")
        return v


class KBMatch(BaseModel):
    """A retrieved knowledge-base chunk cited as supporting evidence."""

    source_file: str
    section_heading: str
    score: float = Field(..., ge=0.0, le=1.0)
    snippet: str


class TriageOutput(BaseModel):
    """Structured, validated triage decision returned by the pipeline."""

    product: str
    product_area: str
    category: Category
    urgency: Urgency
    confidence: float = Field(..., ge=0.0, le=1.0)
    reasoning: str
    matching_kb_articles: list[KBMatch] = Field(default_factory=list)
    retrieval_confidence_note: Optional[str] = Field(
        default=None,
        description=(
            "Set when retrieval confidence is low — explicitly flags that "
            "the KB match may not be reliable, instead of fabricating one."
        ),
    )
    recommended_team: str
    draft_first_response: str

    # Observability metadata
    prompt_version: str
    model_name: str
    latency_ms: float
    tokens_used: int
