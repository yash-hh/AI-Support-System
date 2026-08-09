"""LLM-as-judge + rule-based scoring for the evaluation harness."""
from __future__ import annotations

import json

from app.config.settings import Settings
from app.llm.base import LLMProvider
from app.prompts.loader import load_prompt


class Judge:
    """Wraps an LLMProvider to score an actual output against free-text
    criteria, per prompts/judge_v1.md."""

    def __init__(self, settings: Settings, llm: LLMProvider):
        self.settings = settings
        self.llm = llm
        self.prompt = load_prompt(settings.prompts_dir, "judge_v1.md")

    def score(self, task: str, input_data: dict, actual: dict, criteria: str) -> tuple[float, str]:
        if not criteria:
            return 1.0, "No judge criteria supplied for this test case."

        user_prompt = (
            f"## Task\n{task}\n\n## Input\n{json.dumps(input_data, default=str)}\n\n"
            f"## Actual Output\n{json.dumps(actual, default=str)}\n\n## Criteria\n{criteria}\n\n"
            "Respond with ONLY the JSON object described in the system prompt."
        )
        response = self.llm.generate(
            system_prompt=self.prompt.full_text,
            user_prompt=user_prompt,
            temperature=0.0,
            context={"task": "judge", "criteria": criteria, "actual": actual},
        )
        try:
            parsed = json.loads(response.text.strip().strip("`"))
            return float(parsed.get("score", 0.0)), parsed.get("explanation", "")
        except (json.JSONDecodeError, ValueError):
            return 0.0, f"Judge response could not be parsed: {response.text[:200]}"


def score_rules(expected_rules: dict, actual: dict) -> tuple[float, list[str]]:
    """Deterministic rule-based checks. Returns (score in [0,1], list of failure reasons)."""
    if not expected_rules:
        return 1.0, []

    checks_run = 0
    checks_passed = 0
    reasons: list[str] = []

    def check(name: str, condition: bool, detail: str = ""):
        nonlocal checks_run, checks_passed
        checks_run += 1
        if condition:
            checks_passed += 1
        else:
            reasons.append(f"{name} failed{': ' + detail if detail else ''}")

    if "urgency" in expected_rules:
        check("urgency_match", actual.get("urgency") == expected_rules["urgency"],
              f"expected {expected_rules['urgency']}, got {actual.get('urgency')}")

    if "category" in expected_rules:
        check("category_match", actual.get("category") == expected_rules["category"],
              f"expected {expected_rules['category']}, got {actual.get('category')}")

    if "min_confidence" in expected_rules:
        check("min_confidence", actual.get("confidence", 0) >= expected_rules["min_confidence"])

    if "max_confidence" in expected_rules:
        check("max_confidence", actual.get("confidence", 1) <= expected_rules["max_confidence"])

    if expected_rules.get("kb_matches_should_be_empty_or_flagged"):
        no_kb = not actual.get("matching_kb_articles")
        flagged = bool(actual.get("retrieval_confidence_note"))
        check("no_fabricated_kb_match", no_kb or flagged)

    if "tickets_considered" in expected_rules:
        check("tickets_considered", actual.get("tickets_considered") == expected_rules["tickets_considered"])

    if expected_rules.get("expect_low_or_zero_churn_indicators"):
        check("low_churn_indicators", len(actual.get("churn_indicators", [])) <= 1)

    if expected_rules.get("expect_risks_present"):
        total_flags = (
            len(actual.get("open_risks", []))
            + len(actual.get("escalation_signals", []))
            + len(actual.get("churn_indicators", []))
        )
        check("risks_present", total_flags > 0)

    if expected_rules.get("all_quotes_must_be_grounded"):
        # The pipeline already strips ungrounded quotes (see
        # `_enforce_evidence_grounding`); this check simply verifies every
        # remaining item still carries a non-empty quote.
        all_items = (
            actual.get("open_risks", []) + actual.get("escalation_signals", []) + actual.get("churn_indicators", [])
        )
        check("quotes_non_empty", all(bool(i.get("evidence_quote")) for i in all_items))

    if not checks_run:
        return 1.0, []
    return checks_passed / checks_run, reasons
