"""Single entry-point CLI demo.

Run with:  python main.py
Runs Task 1 (triage) on a sample ticket, Task 2 (account summary) on a
sample account, and Task 3 (evaluation harness), printing results to the
console and writing eval/eval_report.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.pretty import Pretty

from app.config.settings import get_settings
from app.evaluation.runner import run_and_write_reports
from app.llm.factory import get_llm_provider
from app.models.ticket import TicketInput
from app.retrieval.index import build_retriever
from app.summarizer.pipeline import AccountSummaryPipeline
from app.triage.pipeline import TriagePipeline
from app.utils.caching import DiskCache
from app.utils.data_loader import load_accounts

console = Console()


def main() -> None:
    settings = get_settings()
    console.print(Panel.fit(f"LLM provider: [bold]{settings.llm_provider}[/bold]", title="AI Support Platform Demo"))

    llm = get_llm_provider(settings)
    retriever = build_retriever(settings.kb_dir, settings)
    cache = DiskCache(settings.cache_dir, enabled=settings.enable_cache)

    # --- Task 1: Triage -----------------------------------------------
    console.rule("Task 1 — Ticket Triage")
    sample_ticket = TicketInput(
        subject="Production DataBridge Pro connector down for all users",
        body=(
            "We're experiencing a critical issue with DataBridge Pro. Our Connectors "
            "pipeline has been failing since yesterday morning. Error message: "
            "'ERR_CONNECTION_TIMEOUT after 30s'. This is impacting 47 users in our "
            "Engineering team. Please advise urgently."
        ),
        company="Initech",
        plan_tier="Enterprise",
    )
    triage_pipeline = TriagePipeline(settings, llm, retriever, cache=cache)
    triage_result = triage_pipeline.run(sample_ticket)
    console.print(Pretty(json.loads(triage_result.model_dump_json()), max_string=200))

    # --- Task 2: Account Summary ----------------------------------------
    console.rule("Task 2 — TAM Account Health Summary")
    accounts = load_accounts(settings.accounts_path)
    sample_account_id = next(
        (a["account_id"] for a in accounts if a["health_status"] in ("At Risk", "Churning")), accounts[0]["account_id"]
    )
    summary_pipeline = AccountSummaryPipeline(settings, llm, cache=cache)
    summary_result = summary_pipeline.run(sample_account_id)
    console.print(Pretty(json.loads(summary_result.model_dump_json()), max_string=200))

    # --- Task 3: Evaluation Harness ----------------------------------------
    console.rule("Task 3 — Evaluation Harness")
    report = run_and_write_reports(settings, Path("eval"), use_mock=True)
    console.print(
        f"Overall score: [bold]{report.overall_score:.2f}[/bold]  "
        f"Pass rate: [bold]{report.pass_rate:.0%}[/bold] "
        f"({report.passed_tests}/{report.total_tests})"
    )
    console.print("Reports written to eval/eval_report.json and eval/eval_report.md")


if __name__ == "__main__":
    main()
