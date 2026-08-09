"""Pydantic schemas for Task 3 — Evaluation Harness."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class TestCase(BaseModel):
    """One evaluation fixture for either the triage or summariser pipeline."""

    test_name: str
    task: Literal["triage", "account_summary"]
    description: str
    input: dict[str, Any]
    # Rule-based expectations checked deterministically.
    expected_rules: dict[str, Any] = Field(default_factory=dict)
    # Free-text criteria handed to the LLM-as-judge.
    judge_criteria: Optional[str] = None
    is_adversarial: bool = False
    tags: list[str] = Field(default_factory=list)


class TestResult(BaseModel):
    """Result of running one TestCase through its pipeline + scorers."""

    test_name: str
    task: str
    expected: dict[str, Any]
    actual: dict[str, Any]
    score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    reason: str
    rule_score: Optional[float] = None
    judge_score: Optional[float] = None
    is_adversarial: bool = False
    latency_ms: float = 0.0


class EvalReport(BaseModel):
    """Aggregate report across all test cases, per task and overall."""

    generated_at: str
    overall_score: float
    pass_rate: float
    total_tests: int
    passed_tests: int
    failed_tests: int
    by_task: dict[str, dict[str, float]]
    results: list[TestResult]
    coverage_summary: dict[str, Any]
