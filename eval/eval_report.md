# Evaluation Report

**Generated:** 2026-08-09T06:52:24.076749+00:00
**Overall score:** 0.99
**Pass rate:** 100% (13/13)

## By Task

| Task | Count | Pass Rate | Avg Score |
|------|-------|-----------|-----------|
| account_summary | 6.0 | 100% | 1.00 |
| triage | 7.0 | 100% | 0.99 |

## Coverage

- Total test cases: 13
- Adversarial cases: 6
- Tasks covered: account_summary, triage
- Tags: adversarial, ambiguous, category, conflicting_signals, determinism, edge_case, error_handling, hallucination_check, happy_path, invalid_input, low_information, no_kb_match, risk_detection, sparse_data, urgency

## Test Results

| Test | Task | Score | Pass | Reason |
|------|------|-------|------|--------|
| triage_clear_p1_outage | triage | 0.93 | ✅ | Judge: Matched 3 criterion keyword(s) against the actual output. |
| triage_clear_feature_request | triage | 1.00 | ✅ | Judge: Matched 7 criterion keyword(s) against the actual output. |
| triage_billing_phrased_as_bug | triage | 1.00 | ✅ | Judge: Matched 6 criterion keyword(s) against the actual output. |
| triage_ambiguous_multi_product | triage | 1.00 | ✅ | Judge: Matched 4 criterion keyword(s) against the actual output. |
| triage_no_kb_match | triage | 1.00 | ✅ | Judge: Matched 9 criterion keyword(s) against the actual output. |
| triage_minimal_input | triage | 1.00 | ✅ | Judge: Matched 5 criterion keyword(s) against the actual output. |
| triage_conflicting_urgency_signals | triage | 1.00 | ✅ | Judge: Matched 6 criterion keyword(s) against the actual output. |
| account_summary_healthy_account | account_summary | 1.00 | ✅ | Judge: Matched 7 criterion keyword(s) against the actual output. |
| account_summary_at_risk_account | account_summary | 1.00 | ✅ | Judge: Matched 7 criterion keyword(s) against the actual output. |
| account_summary_invalid_account_id | account_summary | 1.00 | ✅ | Expected exception AccountNotFoundError raised as designed. |
| account_summary_no_recent_tickets | account_summary | 1.00 | ✅ | Judge: Matched 9 criterion keyword(s) against the actual output. |
| account_summary_determinism_check | account_summary | 1.00 | ✅ | All rule checks and judge criteria satisfied. |
| account_summary_evidence_grounding | account_summary | 1.00 | ✅ | All rule checks and judge criteria satisfied. |
