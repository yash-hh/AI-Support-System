"""Streamlit demo UI — bonus deliverable.

Run with: streamlit run streamlit_app.py

A thin, non-technical-friendly UI over Tasks 1 and 2, plus an eval-results
tab so a reviewer can see everything in one place.
"""
from __future__ import annotations

import json

import streamlit as st

from app.config.settings import get_settings
from app.evaluation.runner import run_and_write_reports
from app.llm.factory import get_llm_provider
from app.models.ticket import TicketInput
from app.retrieval.index import build_retriever
from app.summarizer.pipeline import AccountNotFoundError, AccountSummaryPipeline
from app.triage.pipeline import TriagePipeline
from app.utils.caching import DiskCache
from app.utils.data_loader import load_accounts, load_tickets

st.set_page_config(page_title="AI Support & TAM Platform", layout="wide")


@st.cache_resource
def _boot():
    settings = get_settings()
    llm = get_llm_provider(settings)
    retriever = build_retriever(settings.kb_dir, settings)
    cache = DiskCache(settings.cache_dir, enabled=settings.enable_cache)
    return settings, llm, retriever, cache


settings, llm, retriever, cache = _boot()
triage_pipeline = TriagePipeline(settings, llm, retriever, cache=cache)
summary_pipeline = AccountSummaryPipeline(settings, llm, cache=cache)

st.title("AI Support & TAM Platform")
st.caption(
    f"LLM provider: **{settings.llm_provider}** (effective: **{llm.name}**) · "
    f"KB chunks indexed: **{len(retriever.chunks)}**"
)

tab_triage, tab_summary, tab_eval = st.tabs(["🎫 Ticket Triage", "📊 Account Health", "✅ Evaluation"])

with tab_triage:
    st.subheader("Intelligent Ticket Triage")
    with st.sidebar:
        st.header("Ticket Input")
        tickets = load_tickets(settings.tickets_path)
        use_sample = st.checkbox("Load a sample ticket from the dataset", value=True)
        if use_sample:
            idx = st.number_input("Sample ticket index", min_value=0, max_value=len(tickets) - 1, value=0)
            sample = tickets[idx]
            default_subject, default_body = sample["subject"], sample["body"]
        else:
            default_subject, default_body = "", ""
        subject = st.text_input("Subject", value=default_subject)
        body = st.text_area("Body", value=default_body, height=200)
        run_triage = st.button("Run Triage", type="primary")

    if run_triage and subject and body:
        with st.spinner("Running triage pipeline..."):
            try:
                result = triage_pipeline.run(TicketInput(subject=subject, body=body))
            except Exception as exc:  # noqa: BLE001
                st.error(f"Triage failed: {exc}")
                result = None

        if result:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Category", result.category.value)
            col2.metric("Urgency", result.urgency.value)
            col3.metric("Confidence", f"{result.confidence:.0%}")
            col4.metric("Latency", f"{result.latency_ms:.0f} ms")

            st.markdown(f"**Recommended team:** {result.recommended_team}")
            st.markdown("**Reasoning**")
            st.info(result.reasoning)

            if result.retrieval_confidence_note:
                st.warning(result.retrieval_confidence_note)

            st.markdown("**Draft first response**")
            st.text_area("Draft", value=result.draft_first_response, height=150, label_visibility="collapsed")

            st.markdown("**Retrieved knowledge-base articles**")
            if result.matching_kb_articles:
                for kb in result.matching_kb_articles:
                    with st.expander(f"{kb.section_heading}  ·  score {kb.score:.2f}  ·  {kb.source_file}"):
                        st.text(kb.snippet)
            else:
                st.write("No knowledge-base article cleared the similarity threshold.")

with tab_summary:
    st.subheader("TAM Account Health Summariser")
    accounts = load_accounts(settings.accounts_path)
    account_options = {f"{a['company']} ({a['account_id']})": a["account_id"] for a in accounts}
    choice = st.selectbox("Choose account", list(account_options.keys()))
    run_summary = st.button("Generate Account Brief", type="primary")

    if run_summary:
        account_id = account_options[choice]
        with st.spinner("Generating account brief..."):
            try:
                result = summary_pipeline.run(account_id)
            except AccountNotFoundError as exc:
                st.error(str(exc))
                result = None

        if result:
            st.markdown("### Executive Summary")
            st.write(result.executive_summary)

            c1, c2, c3 = st.columns(3)
            c1.metric("Tickets considered (90d)", result.tickets_considered)
            c2.metric("Open risks", len(result.open_risks))
            c3.metric("Churn indicators", len(result.churn_indicators))

            def _render_risks(title, items):
                st.markdown(f"### {title}")
                if not items:
                    st.write("None identified.")
                for item in items:
                    st.markdown(f"**{item.signal}** — _{item.severity}_")
                    st.caption(f"“{item.evidence_quote}” — {item.source}")

            _render_risks("Open Risks", result.open_risks)
            _render_risks("Escalation Signals", result.escalation_signals)
            _render_risks("Churn Indicators", result.churn_indicators)

            st.markdown("### Talking Points")
            for tp in result.talking_points:
                st.write(f"- {tp}")

            st.markdown("### Recommended Actions")
            for ra in result.recommended_actions:
                st.write(f"- {ra}")

with tab_eval:
    st.subheader("Evaluation Harness")
    st.write("Runs all triage + account-summary test cases (offline mock provider by default).")
    if st.button("Run Evaluation Harness"):
        with st.spinner("Running evaluation harness..."):
            report = run_and_write_reports(settings, __import__("pathlib").Path("eval"), use_mock=True)
        st.metric("Overall score", f"{report.overall_score:.2f}")
        st.metric("Pass rate", f"{report.pass_rate:.0%}", f"{report.passed_tests}/{report.total_tests}")
        st.json(json.loads(report.model_dump_json()))
