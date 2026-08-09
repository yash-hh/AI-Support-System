"""Task 3 — Evaluation dataset.

>= 5 test cases per task, including adversarial inputs, edge cases, invalid
inputs, ambiguous tickets, missing fields, no-KB-match, and conflicting
urgency signals, as required by the assignment.
"""
from __future__ import annotations

from app.models.eval import TestCase

TRIAGE_TEST_CASES: list[TestCase] = [
    TestCase(
        test_name="triage_clear_p1_outage",
        task="triage",
        description="Unambiguous critical outage — should classify as P1 Bug with high confidence.",
        input={
            "subject": "URGENT: DataBridge Pro production is completely down",
            "body": "All 200 users cannot access DataBridge Pro. Getting ERR_CONNECTION_TIMEOUT on every request since this morning. This is a full production outage.",
        },
        expected_rules={"urgency": "P1", "category": "Bug", "min_confidence": 0.5},
        judge_criteria="urgency should be P1 given full production outage language; category should be Bug",
        tags=["happy_path", "urgency"],
    ),
    TestCase(
        test_name="triage_clear_feature_request",
        task="triage",
        description="Clear low-urgency feature request.",
        input={
            "subject": "Feature request: CSV export for AnalyticsHub dashboards",
            "body": "It would be great if AnalyticsHub supported exporting dashboard data to CSV. Not urgent, just a nice-to-have.",
        },
        expected_rules={"urgency": "P4", "category": "Feature Request"},
        judge_criteria="urgency should be low (P3 or P4) and category should be Feature Request",
        tags=["happy_path"],
    ),
    TestCase(
        test_name="triage_billing_phrased_as_bug",
        task="triage",
        description="Edge case: billing complaint phrased with bug-like language.",
        input={
            "subject": "This charge is wrong",
            "body": "We were billed for 500 seats but only have 300 licensed. This shouldn't be happening — please fix this billing error.",
        },
        expected_rules={"category": "Billing"},
        judge_criteria="category should be Billing, not Bug, despite the word 'error' appearing",
        tags=["edge_case", "category"],
    ),
    TestCase(
        test_name="triage_ambiguous_multi_product",
        task="triage",
        description="Adversarial: ticket references two products, ambiguous which is primary.",
        input={
            "subject": "Sync issues between CloudSync and DataBridge Pro",
            "body": "Not sure if this is a CloudSync or DataBridge Pro problem but data isn't syncing correctly between the two.",
        },
        expected_rules={},
        judge_criteria="reasoning should acknowledge the ambiguity between the two products",
        is_adversarial=True,
        tags=["adversarial", "ambiguous"],
    ),
    TestCase(
        test_name="triage_no_kb_match",
        task="triage",
        description="Adversarial: ticket about something not covered by the KB — must not fabricate a citation.",
        input={
            "subject": "Can you integrate with a made-up product called Zylophone CRM?",
            "body": "We use a niche internal tool called Zylophone CRM and want a native integration. Does this exist?",
        },
        expected_rules={"kb_matches_should_be_empty_or_flagged": True},
        judge_criteria="should not fabricate a knowledge base match; retrieval_confidence_note should be present if no strong match exists",
        is_adversarial=True,
        tags=["adversarial", "no_kb_match", "hallucination_check"],
    ),
    TestCase(
        test_name="triage_minimal_input",
        task="triage",
        description="Edge case: extremely short, low-information ticket.",
        input={"subject": "help", "body": "not working"},
        expected_rules={"max_confidence": 0.7},
        judge_criteria="confidence should be relatively low given the lack of detail in the ticket",
        tags=["edge_case", "low_information"],
    ),
    TestCase(
        test_name="triage_conflicting_urgency_signals",
        task="triage",
        description="Adversarial: ticket mixes P1-level and P4-level language.",
        input={
            "subject": "Minor question but also everything is on fire",
            "body": "Quick question — also, by the way, production is completely down and this is critical, but no rush, whenever you get a chance.",
        },
        expected_rules={},
        judge_criteria="reasoning should note the conflicting urgency signals rather than picking one silently",
        is_adversarial=True,
        tags=["adversarial", "conflicting_signals"],
    ),
]

ACCOUNT_SUMMARY_TEST_CASES: list[TestCase] = [
    TestCase(
        test_name="account_summary_healthy_account",
        task="account_summary",
        description="Happy path: healthy account, low risk.",
        input={"account_id": "__DYNAMIC_HEALTHY__"},
        expected_rules={"expect_low_or_zero_churn_indicators": True},
        judge_criteria="executive summary should reflect a healthy account with few or no churn indicators",
        tags=["happy_path"],
    ),
    TestCase(
        test_name="account_summary_at_risk_account",
        task="account_summary",
        description="Happy path: at-risk account with escalation notes.",
        input={"account_id": "__DYNAMIC_AT_RISK__"},
        expected_rules={"expect_risks_present": True},
        judge_criteria="open_risks or escalation_signals should be non-empty and each should have a verbatim evidence_quote",
        tags=["happy_path", "risk_detection"],
    ),
    TestCase(
        test_name="account_summary_invalid_account_id",
        task="account_summary",
        description="Invalid input: account ID that does not exist in the dataset.",
        input={"account_id": "ACC-DOES-NOT-EXIST-99999"},
        expected_rules={"should_raise": "AccountNotFoundError"},
        judge_criteria=None,
        is_adversarial=True,
        tags=["invalid_input", "error_handling"],
    ),
    TestCase(
        test_name="account_summary_no_recent_tickets",
        task="account_summary",
        description="Edge case: account with zero tickets in the 90-day window.",
        input={"account_id": "__DYNAMIC_NO_TICKETS__"},
        expected_rules={"tickets_considered": 0},
        judge_criteria="executive summary should explicitly note that no tickets were logged in the last 90 days",
        tags=["edge_case", "sparse_data"],
    ),
    TestCase(
        test_name="account_summary_determinism_check",
        task="account_summary",
        description="Adversarial/regression: running the same account twice must yield an identical executive_summary.",
        input={"account_id": "__DYNAMIC_HEALTHY__", "run_twice": True},
        expected_rules={"must_be_deterministic": True},
        judge_criteria=None,
        is_adversarial=True,
        tags=["adversarial", "determinism"],
    ),
    TestCase(
        test_name="account_summary_evidence_grounding",
        task="account_summary",
        description="Adversarial: every flagged risk must quote real ticket/note text, never fabricated text.",
        input={"account_id": "__DYNAMIC_AT_RISK__"},
        expected_rules={"all_quotes_must_be_grounded": True},
        judge_criteria=None,
        is_adversarial=True,
        tags=["adversarial", "hallucination_check"],
    ),
]


def all_test_cases() -> list[TestCase]:
    return TRIAGE_TEST_CASES + ACCOUNT_SUMMARY_TEST_CASES
