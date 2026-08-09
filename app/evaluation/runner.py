"""Task 3 — Evaluation harness runner.

Evaluation Dataset -> Runner -> (LLM-as-judge + Rule-based Validation) ->
Scoring -> Markdown/JSON report.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config.settings import Settings
from app.evaluation.dataset import all_test_cases
from app.evaluation.judge import Judge, score_rules
from app.llm.base import LLMError
from app.llm.factory import get_llm_provider
from app.models.eval import EvalReport, TestResult
from app.models.ticket import TicketInput
from app.retrieval.index import build_retriever
from app.summarizer.pipeline import AccountNotFoundError, AccountSummaryPipeline
from app.triage.pipeline import TriagePipeline
from app.utils.data_loader import load_accounts, load_tickets
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _resolve_dynamic_account_ids(settings: Settings) -> dict[str, str]:
    """Picks concrete account_ids from the dataset for the `__DYNAMIC_*__`
    placeholders in dataset.py, so test cases stay valid even if the
    underlying mock dataset changes."""
    accounts = load_accounts(settings.accounts_path)
    tickets = load_tickets(settings.tickets_path)

    healthy = next((a for a in accounts if a["health_status"] == "Healthy"), accounts[0])
    at_risk = next(
        (a for a in accounts if a["health_status"] in ("At Risk", "Churning") and a.get("escalation_notes")),
        accounts[1] if len(accounts) > 1 else accounts[0],
    )

    from app.utils.data_loader import get_account_tickets

    no_tickets = next(
        (a for a in accounts if len(get_account_tickets(a["account_id"], tickets)) == 0),
        accounts[-1],
    )

    return {
        "__DYNAMIC_HEALTHY__": healthy["account_id"],
        "__DYNAMIC_AT_RISK__": at_risk["account_id"],
        "__DYNAMIC_NO_TICKETS__": no_tickets["account_id"],
    }


class EvalRunner:
    def __init__(self, settings: Settings, use_mock: bool = False):
        """`use_mock=True` (default) keeps the harness free, fast, and
        deterministic — appropriate for CI and for grading without an API
        key. Set False to evaluate against the real configured provider
        (e.g. Gemini) before a production rollout.
        """
        self.settings = settings
        self.llm = get_llm_provider(settings, force_mock=use_mock)
        self.retriever = build_retriever(settings.kb_dir, settings, force_hashing=use_mock)
        self.triage_pipeline = TriagePipeline(settings, self.llm, self.retriever, cache=None)
        self.summary_pipeline = AccountSummaryPipeline(settings, self.llm, cache=None)
        self.judge = Judge(settings, self.llm)
        self.account_alias = _resolve_dynamic_account_ids(settings)

    def run_all(self) -> EvalReport:
        results: list[TestResult] = []
        for tc in all_test_cases():
            results.append(self._run_one(tc))

        total = len(results)
        passed = sum(1 for r in results if r.passed)
        overall_score = round(sum(r.score for r in results) / total, 4) if total else 0.0

        by_task: dict[str, dict[str, float]] = {}
        for task in {r.task for r in results}:
            task_results = [r for r in results if r.task == task]
            by_task[task] = {
                "count": len(task_results),
                "pass_rate": round(sum(1 for r in task_results if r.passed) / len(task_results), 4),
                "avg_score": round(sum(r.score for r in task_results) / len(task_results), 4),
            }

        coverage_summary = {
            "total_test_cases": total,
            "adversarial_cases": sum(1 for r in results if r.is_adversarial),
            "tasks_covered": sorted({r.task for r in results}),
            "tags": sorted({tag for tc in all_test_cases() for tag in tc.tags}),
        }

        return EvalReport(
            generated_at=datetime.now(timezone.utc).isoformat(),
            overall_score=overall_score,
            pass_rate=round(passed / total, 4) if total else 0.0,
            total_tests=total,
            passed_tests=passed,
            failed_tests=total - passed,
            by_task=by_task,
            results=results,
            coverage_summary=coverage_summary,
        )

    def _run_one(self, tc) -> TestResult:
        start = time.perf_counter()
        try:
            if tc.task == "triage":
                actual = self._run_triage(tc)
            else:
                actual = self._run_account_summary(tc)
        except (AccountNotFoundError, LLMError, Exception) as exc:  # noqa: BLE001 - eval must never crash the run
            latency_ms = (time.perf_counter() - start) * 1000
            expected_exc = tc.expected_rules.get("should_raise")
            raised_expected = expected_exc is not None and type(exc).__name__ == expected_exc
            return TestResult(
                test_name=tc.test_name,
                task=tc.task,
                expected=tc.expected_rules,
                actual={"error": str(exc), "error_type": type(exc).__name__},
                score=1.0 if raised_expected else 0.0,
                passed=raised_expected,
                reason=(
                    f"Expected exception {expected_exc} raised as designed."
                    if raised_expected
                    else f"Unhandled exception: {exc}"
                ),
                is_adversarial=tc.is_adversarial,
                latency_ms=round(latency_ms, 2),
            )

        latency_ms = (time.perf_counter() - start) * 1000
        rule_score, rule_reasons = score_rules(tc.expected_rules, actual)

        judge_score = None
        judge_reason = ""
        if tc.judge_criteria:
            judge_score, judge_reason = self.judge.score(tc.task, tc.input, actual, tc.judge_criteria)

        if judge_score is not None:
            final_score = round((rule_score + judge_score) / 2, 4)
        else:
            final_score = round(rule_score, 4)

        passed = final_score >= 0.6
        reason_parts = []
        if rule_reasons:
            reason_parts.append("Rule failures: " + "; ".join(rule_reasons))
        if judge_reason:
            reason_parts.append(f"Judge: {judge_reason}")
        if not reason_parts:
            reason_parts.append("All rule checks and judge criteria satisfied.")

        return TestResult(
            test_name=tc.test_name,
            task=tc.task,
            expected=tc.expected_rules,
            actual=actual,
            score=final_score,
            passed=passed,
            reason=" | ".join(reason_parts),
            rule_score=round(rule_score, 4),
            judge_score=judge_score,
            is_adversarial=tc.is_adversarial,
            latency_ms=round(latency_ms, 2),
        )

    def _run_triage(self, tc) -> dict:
        ticket = TicketInput(subject=tc.input["subject"], body=tc.input["body"])
        output = self.triage_pipeline.run(ticket)
        return json.loads(output.model_dump_json())

    def _run_account_summary(self, tc) -> dict:
        account_id = tc.input["account_id"]
        account_id = self.account_alias.get(account_id, account_id)

        output = self.summary_pipeline.run(account_id)

        if tc.input.get("run_twice"):
            output2 = self.summary_pipeline.run(account_id)
            if output.executive_summary != output2.executive_summary:
                raise AssertionError(
                    "Determinism check failed: executive_summary differed across two runs with identical input."
                )

        result = json.loads(output.model_dump_json())

        if tc.expected_rules.get("all_quotes_must_be_grounded"):
            account = next(a for a in load_accounts(self.settings.accounts_path) if a["account_id"] == account_id)
            tickets = load_tickets(self.settings.tickets_path)
            valid_texts = list(account.get("escalation_notes", [])) + [t["body"] for t in tickets] + [
                t["subject"] for t in tickets
            ]
            all_items = result["open_risks"] + result["escalation_signals"] + result["churn_indicators"]
            ungrounded = [i for i in all_items if not any(i["evidence_quote"] in s for s in valid_texts)]
            if ungrounded:
                raise AssertionError(f"Found {len(ungrounded)} ungrounded evidence quote(s).")

        return result


def render_markdown_report(report: EvalReport) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"**Generated:** {report.generated_at}",
        f"**Overall score:** {report.overall_score:.2f}",
        f"**Pass rate:** {report.pass_rate:.0%} ({report.passed_tests}/{report.total_tests})",
        "",
        "## By Task",
        "",
        "| Task | Count | Pass Rate | Avg Score |",
        "|------|-------|-----------|-----------|",
    ]
    for task, stats in report.by_task.items():
        lines.append(f"| {task} | {stats['count']} | {stats['pass_rate']:.0%} | {stats['avg_score']:.2f} |")

    lines += [
        "",
        "## Coverage",
        "",
        f"- Total test cases: {report.coverage_summary['total_test_cases']}",
        f"- Adversarial cases: {report.coverage_summary['adversarial_cases']}",
        f"- Tasks covered: {', '.join(report.coverage_summary['tasks_covered'])}",
        f"- Tags: {', '.join(report.coverage_summary['tags'])}",
        "",
        "## Test Results",
        "",
        "| Test | Task | Score | Pass | Reason |",
        "|------|------|-------|------|--------|",
    ]
    for r in report.results:
        status = "✅" if r.passed else "❌"
        reason = r.reason.replace("|", "\\|")[:160]
        lines.append(f"| {r.test_name} | {r.task} | {r.score:.2f} | {status} | {reason} |")

    return "\n".join(lines) + "\n"


def run_and_write_reports(settings: Settings, output_dir: Path, use_mock: bool = True) -> EvalReport:
    runner = EvalRunner(settings, use_mock=use_mock)
    report = runner.run_all()

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "eval_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    (output_dir / "eval_report.md").write_text(render_markdown_report(report), encoding="utf-8")

    logger.info(
        "eval_complete",
        overall_score=report.overall_score,
        pass_rate=report.pass_rate,
        passed=report.passed_tests,
        total=report.total_tests,
    )
    return report
