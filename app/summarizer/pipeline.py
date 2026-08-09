"""Task 2 — TAM Account Health Summariser pipeline.

Account ID -> load account + last-90-day tickets -> prompt builder -> LLM
(temperature=0) -> structured JSON, post-processed for determinism.
"""
from __future__ import annotations

import json
import time

from pydantic import ValidationError

from app.config.settings import Settings
from app.llm.base import LLMError, LLMProvider
from app.models.account import AccountSummaryOutput, RiskSignal
from app.prompts.loader import load_prompt
from app.utils.caching import DiskCache
from app.utils.data_loader import get_account, get_account_tickets, load_accounts, load_tickets
from app.utils.logging import get_logger

logger = get_logger(__name__)


class AccountNotFoundError(Exception):
    pass


class SummaryGenerationError(Exception):
    """Raised when the LLM's response could not be parsed as valid JSON,
    even after the provider-level truncation retry. Deliberately distinct
    from returning an empty-but-"successful" summary — an account brief
    with a blank executive_summary and zero risks would look identical to
    "this account is perfectly healthy" to a TAM reading it, which is far
    worse than a visible error.
    """


def _build_prompt(account: dict, tickets: list[dict]) -> str:
    ticket_lines = "\n".join(
        f"- [{t['ticket_id']}] ({t['urgency']}, {t['status']}) {t['subject']}: {t['body'][:300]}"
        for t in tickets
    ) or "(no tickets in the last 90 days)"

    notes = "\n".join(f"- {n}" for n in account.get("escalation_notes", [])) or "(none recorded)"

    return (
        f"## Account\n{json.dumps({k: v for k, v in account.items() if k != 'escalation_notes'}, indent=2)}\n\n"
        f"## Escalation Notes\n{notes}\n\n"
        f"## Tickets (last 90 days, n={len(tickets)})\n{ticket_lines}\n\n"
        "Respond with ONLY the JSON object described in the system prompt."
    )


class AccountSummaryPipeline:
    def __init__(self, settings: Settings, llm: LLMProvider, cache: DiskCache | None = None):
        self.settings = settings
        self.llm = llm
        self.cache = cache
        self.prompt = load_prompt(settings.prompts_dir, "summarizer_v1.md")
        self._tickets = load_tickets(settings.tickets_path)
        self._accounts = load_accounts(settings.accounts_path)

    def run(self, account_id: str, window_days: int = 90) -> AccountSummaryOutput:
        start = time.perf_counter()
        account = get_account(account_id, self._accounts)
        if account is None:
            raise AccountNotFoundError(f"No account found for account_id={account_id!r}")

        tickets = get_account_tickets(account_id, self._tickets, days=window_days)
        temperature = self.settings.llm_temperature_summary  # near-zero for determinism

        user_prompt = _build_prompt(account, tickets)

        cache_key = None
        cached = None
        if self.cache:
            cache_key = self.cache.make_key("account_summary", self.prompt.version, account_id, window_days, len(tickets))
            cached = self.cache.get(cache_key)

        if cached:
            raw_text = cached["text"]
            model_name = cached["model_name"]
            tokens_used = cached["tokens_used"]
            logger.info("summary_cache_hit", key=cache_key)
            parsed = self._parse_llm_json(raw_text)
        else:
            try:
                response = self.llm.generate(
                    system_prompt=self.prompt.full_text,
                    user_prompt=user_prompt,
                    temperature=temperature,
                    max_tokens=self.settings.llm_max_tokens_summary,
                    context={"task": "account_summary", "account": account, "tickets": tickets},
                )
            except LLMError as exc:
                logger.error("summary_llm_failed", error=str(exc))
                raise
            raw_text = response.text
            model_name = response.model_name
            tokens_used = response.tokens_used

            parsed = self._parse_llm_json(raw_text)

            # Only cache once we know the response actually parses — caching
            # a truncated/malformed response would otherwise make every
            # subsequent call replay the same broken payload from disk
            # until the cache directory is cleared by hand.
            if self.cache and cache_key and parsed is not None:
                self.cache.set(cache_key, {"text": raw_text, "model_name": model_name, "tokens_used": tokens_used})

        if parsed is None:
            raise SummaryGenerationError(
                f"LLM response for account_id={account_id!r} could not be parsed as JSON "
                "even after the provider's truncation-retry. See the "
                "'summary_json_parse_failed' log entry for the raw payload."
            )

        parsed = self._enforce_evidence_grounding(parsed, account, tickets)

        total_latency_ms = (time.perf_counter() - start) * 1000

        try:
            output = AccountSummaryOutput(
                account_id=account_id,
                company=account.get("company", "Unknown"),
                executive_summary=parsed.get("executive_summary", ""),
                open_risks=[RiskSignal(**r) for r in parsed.get("open_risks", [])],
                escalation_signals=[RiskSignal(**r) for r in parsed.get("escalation_signals", [])],
                churn_indicators=[RiskSignal(**r) for r in parsed.get("churn_indicators", [])],
                talking_points=parsed.get("talking_points", []),
                recommended_actions=parsed.get("recommended_actions", []),
                tickets_considered=len(tickets),
                window_days=window_days,
                prompt_version=self.prompt.version,
                model_name=model_name,
                latency_ms=round(total_latency_ms, 2),
                tokens_used=tokens_used,
                temperature=temperature,
            )
        except (ValidationError, ValueError) as exc:
            logger.error("summary_output_validation_failed", error=str(exc), raw=raw_text[:500])
            raise

        logger.info(
            "summary_complete",
            account_id=account_id,
            risks=len(output.open_risks),
            churn_indicators=len(output.churn_indicators),
            latency_ms=output.latency_ms,
        )
        return output

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict | None:
        """Returns the parsed dict, or None if the text is not valid JSON
        (e.g. truncated mid-object). None is a deliberate sentinel distinct
        from `{}` — callers must treat it as a hard failure, not an
        empty-but-valid summary.
        """
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error("summary_json_parse_failed", error=str(exc), raw=raw_text[:800])
            return None

    @staticmethod
    def _enforce_evidence_grounding(parsed: dict, account: dict, tickets: list[dict]) -> dict:
        """Post-processing guardrail: drop any risk/signal/indicator whose
        `evidence_quote` cannot be found verbatim in the source data. This
        is the deterministic backstop for the prompt's "never invent
        evidence" instruction — we do not trust the model's compliance
        alone.
        """
        valid_texts = list(account.get("escalation_notes", []))
        valid_texts += [t["body"] for t in tickets] + [t["subject"] for t in tickets]

        def _is_grounded(quote: str) -> bool:
            if not quote:
                return False
            return any(quote.strip() in source for source in valid_texts)

        for key in ("open_risks", "escalation_signals", "churn_indicators"):
            items = parsed.get(key, [])
            parsed[key] = [item for item in items if _is_grounded(item.get("evidence_quote", ""))]
        return parsed

