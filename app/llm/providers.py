"""Concrete LLM provider implementations.

Real providers are thin REST wrappers (no heavy vendor SDKs required — just
`requests`) so the dependency surface stays small. All three share the same
retry/timeout/error-handling behaviour via `_call_with_retry`.

`MockProvider` is the default: a deterministic, fully offline, rule-based
stand-in that returns schema-valid JSON. It exists so that:
  * the repo runs end-to-end with `pip install -r requirements.txt` and no
    API key (a hard requirement for reviewers who won't provision keys),
  * `pytest` and the eval harness are fast, free, and deterministic in CI,
  * swapping to a real model is a one-line env var change (`LLM_PROVIDER`).
"""
from __future__ import annotations

import json
import re
import time
from typing import Any

import requests

from app.llm.base import LLMError, LLMProvider, LLMResponse, LLMTruncationError
from app.utils.logging import get_logger

logger = get_logger(__name__)


def _call_with_retry(fn, *, max_retries: int, provider_name: str):
    """Run `fn()` with exponential backoff. Raises LLMError on exhaustion."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except (requests.exceptions.RequestException, LLMError) as exc:
            last_exc = exc
            wait = min(2**attempt, 8)
            logger.warning(
                "llm_call_failed",
                provider=provider_name,
                attempt=attempt + 1,
                max_retries=max_retries,
                error=str(exc),
                retry_in_s=wait,
            )
            if attempt < max_retries:
                time.sleep(wait)
    raise LLMError(f"{provider_name} failed after {max_retries + 1} attempts: {last_exc}")


_MAX_TOKEN_BUDGET_CAP = 8192


def _generate_with_truncation_guard(call_fn, *, initial_max_tokens: int, max_retries: int, provider_name: str) -> LLMResponse:
    """Wraps a provider's single-attempt call function (which itself takes
    `max_tokens` and goes through `_call_with_retry` for network-level
    retries) with a second, independent retry loop for *truncation*:
    if the model was cut off mid-response by the token budget
    (`finish_reason` of "length" / "MAX_TOKENS" / "max_tokens" depending on
    provider), doubling the budget and trying again is the correct fix —
    retrying with the *same* budget (what plain network retry does) would
    just reproduce the same truncated response.

    This is what turns "the model ran out of room and produced invalid
    JSON" from a silent, hard-to-diagnose failure (see `design_note.md` ->
    Failure Modes) into either a successful larger-budget response or a
    clearly-typed `LLMTruncationError`.
    """
    max_tokens = initial_max_tokens
    last_response: LLMResponse | None = None

    for attempt in range(2):  # initial attempt + one budget-doubling retry
        response = _call_with_retry(
            lambda: call_fn(max_tokens), max_retries=max_retries, provider_name=provider_name
        )
        if response.finish_reason not in ("length", "MAX_TOKENS", "max_tokens"):
            return response

        last_response = response
        logger.warning(
            "llm_response_truncated",
            provider=provider_name,
            attempt=attempt + 1,
            max_tokens=max_tokens,
            tokens_used=response.tokens_used,
        )
        max_tokens = min(max_tokens * 2, _MAX_TOKEN_BUDGET_CAP)

    raise LLMTruncationError(
        f"{provider_name} response was truncated by the token budget even after doubling to "
        f"{max_tokens} tokens. Last {len(last_response.text) if last_response else 0} chars of "
        "raw output were incomplete JSON — see logs for the truncated payload."
    )


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str, model: str, timeout: float, max_retries: int):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        seed: int | None = 7,
        context: dict | None = None,
    ) -> LLMResponse:
        def _do_call(tokens: int) -> LLMResponse:
            start = time.perf_counter()
            resp = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": tokens,
                    "seed": seed,
                    "response_format": {"type": "json_object"},
                },
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                raise LLMError(f"OpenAI HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            latency_ms = (time.perf_counter() - start) * 1000
            choice = data["choices"][0]
            text = choice["message"]["content"]
            finish_reason = choice.get("finish_reason")
            tokens_used = data.get("usage", {}).get("total_tokens", 0)
            return LLMResponse(
                text=text, model_name=self.model, tokens_used=tokens_used, latency_ms=latency_ms,
                finish_reason=finish_reason, raw=data,
            )

        return _generate_with_truncation_guard(
            _do_call, initial_max_tokens=max_tokens, max_retries=self.max_retries, provider_name=self.name
        )


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout: float, max_retries: int):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        seed: int | None = 7,
        context: dict | None = None,
    ) -> LLMResponse:
        def _do_call(tokens: int) -> LLMResponse:
            start = time.perf_counter()
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.model}:generateContent?key={self.api_key}"
            )
            resp = requests.post(
                url,
                json={
                    "system_instruction": {"parts": [{"text": system_prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": tokens,
                        "responseMimeType": "application/json",
                    },
                },
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                raise LLMError(f"Gemini HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            latency_ms = (time.perf_counter() - start) * 1000
            candidate = data["candidates"][0]
            parts = candidate.get("content", {}).get("parts", [])
            text = parts[0]["text"] if parts else ""
            finish_reason = candidate.get("finishReason")
            tokens_used = data.get("usageMetadata", {}).get("totalTokenCount", 0)
            return LLMResponse(
                text=text, model_name=self.model, tokens_used=tokens_used, latency_ms=latency_ms,
                finish_reason=finish_reason, raw=data,
            )

        return _generate_with_truncation_guard(
            _do_call, initial_max_tokens=max_tokens, max_retries=self.max_retries, provider_name=self.name
        )


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, timeout: float, max_retries: int):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        seed: int | None = 7,
        context: dict | None = None,
    ) -> LLMResponse:
        def _do_call(tokens: int) -> LLMResponse:
            start = time.perf_counter()
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": self.model,
                    "max_tokens": tokens,
                    "temperature": temperature,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
                timeout=self.timeout,
            )
            if resp.status_code != 200:
                raise LLMError(f"Anthropic HTTP {resp.status_code}: {resp.text[:300]}")
            data = resp.json()
            latency_ms = (time.perf_counter() - start) * 1000
            text = "".join(block.get("text", "") for block in data.get("content", []))
            usage = data.get("usage", {})
            tokens_used = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            finish_reason = data.get("stop_reason")
            return LLMResponse(
                text=text, model_name=self.model, tokens_used=tokens_used, latency_ms=latency_ms,
                finish_reason=finish_reason, raw=data,
            )

        return _generate_with_truncation_guard(
            _do_call, initial_max_tokens=max_tokens, max_retries=self.max_retries, provider_name=self.name
        )


# --------------------------------------------------------------------------
# Mock provider — deterministic, offline, heuristic rule engine
# --------------------------------------------------------------------------

_URGENCY_KEYWORDS = {
    "P1": ["outage", "completely down", "production down", "critical outage", "data loss",
           "cannot access", "production is down", "all users", "urgently", "breach",
           "security incident", "locked out"],
    "P2": ["blocked", "failing", "broken", "error", "timeout", "regression", "significant impact"],
    "P3": ["issue", "problem", "slow", "unexpected", "workaround"],
    "P4": ["question", "how do i", "feature request", "cosmetic", "minor", "would be nice",
           "not urgent", "no rush"],
}

_CATEGORY_KEYWORDS = {
    "Bug": ["bug", "error", "exception", "broken", "crash", "unexpected behaviour",
            "unexpected behavior", "down", "outage", "locked out", "not working", "stopped working"],
    "Data Loss": ["data loss", "missing data", "corrupted", "deleted records", "lost data"],
    "Performance": ["slow", "timeout", "latency", "performance", "throughput"],
    "Billing": ["invoice", "billing", "charge", "payment", "plan limit", "seat", "pricing",
                "charged twice", "billed"],
    "Integration": ["integration", "webhook", "api key", "connector", "sso", "third-party"],
    "Onboarding": ["onboarding", "getting started", "new user", "setup", "provisioning"],
    "Feature Request": ["feature request", "would like", "please add", "request:", "enhancement",
                         "would be nice", "would be great"],
    "How-To": ["how do i", "how to", "guidance", "documentation", "instructions"],
}


class MockProvider(LLMProvider):
    """Deterministic offline provider used as the default so the whole
    system is runnable without any API key. Implements the same keyword +
    retrieval-grounded heuristics a first-pass LLM prompt would apply, and
    always emits schema-valid JSON.
    """

    name = "mock"

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1200,
        seed: int | None = 7,
        context: dict | None = None,
    ) -> LLMResponse:
        start = time.perf_counter()
        context = context or {}
        task = context.get("task")
        if task == "triage":
            payload = self._triage(context)
        elif task == "account_summary":
            payload = self._account_summary(context)
        elif task == "judge":
            payload = self._judge(context)
        else:
            payload = {"note": "mock provider received an unrecognised task"}
        latency_ms = (time.perf_counter() - start) * 1000 + 45.0  # simulate realistic latency
        text = json.dumps(payload)
        tokens = max(50, len(user_prompt.split()) + len(text.split()))
        return LLMResponse(text=text, model_name="mock-heuristic-v1", tokens_used=tokens, latency_ms=latency_ms)

    # -- Task 1: triage -----------------------------------------------------
    def _triage(self, context: dict) -> dict:
        subject = (context.get("subject") or "").lower()
        body = (context.get("body") or "").lower()
        full_text = f"{subject} {body}"

        urgency = self._score_keywords(full_text, _URGENCY_KEYWORDS, default="P3")
        category = self._score_keywords(full_text, _CATEGORY_KEYWORDS, default="How-To")

        kb_matches = context.get("kb_matches", [])
        product = context.get("product") or (kb_matches[0]["product"] if kb_matches else "Unknown Product")
        product_area = context.get("product_area") or "General"

        best_score = kb_matches[0]["score"] if kb_matches else 0.0
        confidence = round(min(0.95, 0.5 + best_score * 0.6 + (0.1 if category != "How-To" else 0)), 2)

        word_count = len(full_text.split())
        low_info = word_count < 8

        low_conf_note = None
        if low_info:
            confidence = min(confidence, 0.55)
        no_known_product = context.get("product") is None
        if not kb_matches or best_score < context.get("min_retrieval_score", 0.08) or no_known_product:
            low_conf_note = (
                "Retrieval confidence is low — no strongly matching knowledge-base "
                "article was found for a recognised product. Classification is based "
                "on ticket text only; a human agent should verify before responding."
                if no_known_product and kb_matches
                else
                "Retrieval confidence is low — no strongly matching knowledge-base "
                "article was found. Classification is based on ticket text only; "
                "a human agent should verify before responding."
            )
            confidence = min(confidence, 0.55)

        team_map = {
            "Billing": "Billing & Renewals",
            "Data Loss": "Platform Reliability (Escalations)",
            "Integration": "Integrations Support",
            "Onboarding": "Customer Onboarding",
            "Performance": "Platform Reliability",
            "Bug": "Product Engineering Support",
            "Feature Request": "Product Management",
            "How-To": "Tier-1 Support",
        }
        recommended_team = team_map.get(category, "Tier-1 Support")

        reasoning = (
            f"Urgency set to {urgency} based on signal words found in the ticket text "
            f"(e.g. terms mapped to the {urgency} tier). Category set to '{category}' based on "
            f"the dominant keyword cluster in the subject/body. "
            + ("Ticket text is very short, which limits classification reliability. " if low_info else "")
            + (
                f"Knowledge-base retrieval surfaced {len(kb_matches)} candidate chunk(s); "
                f"the top match scored {best_score:.2f} similarity."
                if kb_matches
                else "No knowledge-base chunks cleared the minimum similarity threshold."
            )
        )

        draft_response = (
            f"Hi there,\n\nThanks for reaching out. We've logged this as a {urgency} "
            f"{category.lower()} ticket"
            + (f" related to {product}" if product != "Unknown Product" else "")
            + ". "
            + (
                "Our team is treating this as high priority and will follow up immediately."
                if urgency in ("P1", "P2")
                else "We'll investigate and get back to you with next steps shortly."
            )
            + (
                f" In the meantime, this article may help: '{kb_matches[0]['section_heading']}'."
                if kb_matches
                else ""
            )
            + "\n\nBest,\nSupport Team"
        )

        return {
            "product": product,
            "product_area": product_area,
            "category": category,
            "urgency": urgency,
            "confidence": confidence,
            "reasoning": reasoning,
            "recommended_team": recommended_team,
            "draft_first_response": draft_response,
            "retrieval_confidence_note": low_conf_note,
        }

    @staticmethod
    def _score_keywords(text: str, keyword_map: dict[str, list[str]], default: str) -> str:
        best_label, best_hits = default, 0
        for label, keywords in keyword_map.items():
            hits = sum(1 for kw in keywords if kw in text)
            if hits > best_hits:
                best_label, best_hits = label, hits
        return best_label

    # -- Task 2: account summary ----------------------------------------
    def _account_summary(self, context: dict) -> dict:
        account = context.get("account", {})
        tickets = context.get("tickets", [])
        notes = account.get("escalation_notes", [])

        risk_keywords = ["competing vendor", "champion left", "frustrat", "considering",
                          "no replacement", "cancel", "downgrade", "unhappy", "escalat"]

        open_risks, churn_indicators, escalation_signals = [], [], []
        for note in notes:
            lower = note.lower()
            hit = any(k in lower for k in risk_keywords)
            entry = {
                "signal": note[:60],
                "evidence_quote": note,
                "source": "escalation_notes",
                "severity": "high" if ("cancel" in lower or "vendor" in lower) else "medium",
            }
            if "cancel" in lower or "vendor" in lower or "churn" in lower:
                churn_indicators.append(entry)
            elif hit:
                escalation_signals.append(entry)
            else:
                open_risks.append(entry)

        for t in tickets:
            if t.get("urgency") in ("P1", "P2") and t.get("status") not in ("Resolved", "Closed"):
                open_risks.append({
                    "signal": f"Open {t['urgency']} ticket: {t['subject'][:50]}",
                    "evidence_quote": t["body"][:200],
                    "source": t["ticket_id"],
                    "severity": "high" if t["urgency"] == "P1" else "medium",
                })

        health = account.get("health_status", "Unknown")
        trend = account.get("usage_trend", "Unknown")
        arr = account.get("arr_usd", 0)
        p1s = account.get("p1_tickets_last_30d", 0)

        exec_summary = (
            f"{account.get('company', 'This account')} is currently rated '{health}' with a "
            f"'{trend}' usage trend on the {account.get('plan_tier', 'Unknown')} plan "
            f"(${arr:,} ARR). Over the last 90 days, {len(tickets)} ticket(s) were logged, "
            f"including {p1s} P1 incident(s) in the last 30 days. "
            f"{len(churn_indicators)} explicit churn indicator(s) and "
            f"{len(escalation_signals)} escalation signal(s) were identified from account notes."
        )

        talking_points = []
        if p1s > 0:
            talking_points.append(f"Acknowledge the {p1s} recent P1 incident(s) and share the remediation plan.")
        if trend == "Declining" or trend == "Inactive":
            talking_points.append("Discuss the drop in usage and identify adoption blockers.")
        if churn_indicators:
            talking_points.append("Directly address the churn/competitive signals raised in escalation notes.")
        if not talking_points:
            talking_points.append("Reinforce positive momentum and explore expansion opportunities.")

        recommended_actions = []
        if churn_indicators:
            recommended_actions.append("Schedule an executive escalation call within 5 business days.")
        if trend in ("Declining", "Inactive"):
            recommended_actions.append("Run a usage/adoption review with the primary contact.")
        if p1s > 0:
            recommended_actions.append("Provide a written root-cause summary for recent P1 tickets.")
        if not recommended_actions:
            recommended_actions.append("Continue standard quarterly cadence; no urgent action required.")

        return {
            "executive_summary": exec_summary,
            "open_risks": open_risks,
            "escalation_signals": escalation_signals,
            "churn_indicators": churn_indicators,
            "talking_points": talking_points,
            "recommended_actions": recommended_actions,
        }

    # -- Judge --------------------------------------------------------------
    def _judge(self, context: dict) -> dict:
        """Very small heuristic judge: rewards presence of expected keys /
        values and penalizes obviously missing structure. Real deployments
        should route this to a real LLM-as-judge (see judge_v1.md)."""
        criteria = (context.get("criteria") or "").lower()
        actual = json.dumps(context.get("actual", {})).lower()
        if not criteria:
            return {"score": 0.8, "verdict": "pass", "explanation": "No criteria supplied; default pass."}
        terms = re.findall(r"[a-z0-9\-]{3,}", criteria)
        hits = sum(1 for t in set(terms) if t in actual)
        score = min(1.0, 0.4 + 0.15 * hits)
        verdict = "pass" if score >= 0.6 else "fail"
        return {
            "score": round(score, 2),
            "verdict": verdict,
            "explanation": f"Matched {hits} criterion keyword(s) against the actual output.",
        }
