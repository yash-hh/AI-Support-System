"""Task 1 — Intelligent Ticket Triage Agent pipeline.

Raw Ticket -> Preprocessing -> Retriever -> Prompt Builder -> LLM ->
Structured JSON -> First Response Generator -> (returned to caller / API)
"""
from __future__ import annotations

import json
import time

from pydantic import ValidationError

from app.config.settings import Settings
from app.llm.base import LLMError, LLMProvider
from app.models.ticket import Category, KBMatch, TicketInput, TriageOutput, Urgency
from app.prompts.loader import load_prompt
from app.retrieval.index import Retriever
from app.utils.caching import DiskCache
from app.utils.logging import get_logger

logger = get_logger(__name__)

_KNOWN_PRODUCTS = ["DataBridge Pro", "CloudSync", "AnalyticsHub", "SecureVault", "WorkflowEngine"]


class TriageGenerationError(Exception):
    """Raised when the LLM's response could not be parsed as valid JSON,
    even after the provider-level truncation retry. Deliberately distinct
    from silently falling back to Pydantic defaults (How-To / P3 / blank
    reasoning) — a triage result that looks plausible but is actually
    empty is worse for an on-call agent than a visible error.
    """


def _preprocess(ticket: TicketInput) -> dict:
    """Light normalization: strip whitespace, detect product mention."""
    text = f"{ticket.subject} {ticket.body}"
    detected_product = next((p for p in _KNOWN_PRODUCTS if p.lower() in text.lower()), None)
    return {"clean_text": text.strip(), "detected_product": detected_product}


def _build_prompt(ticket: TicketInput, retrieved, system_prompt: str) -> str:
    kb_context = "\n\n".join(
        f"[KB #{i+1} | {r.chunk.source_file} | \"{r.chunk.section_heading}\" | score={r.score}]\n{r.chunk.text[:600]}"
        for i, r in enumerate(retrieved)
    ) or "(no knowledge-base chunks cleared the similarity threshold)"

    return (
        f"## Ticket\nSubject: {ticket.subject}\nBody: {ticket.body}\n"
        f"Company: {ticket.company or 'unknown'}\nPlan tier: {ticket.plan_tier or 'unknown'}\n\n"
        f"## Retrieved Knowledge-Base Context\n{kb_context}\n\n"
        "Respond with ONLY the JSON object described in the system prompt."
    )


class TriagePipeline:
    def __init__(self, settings: Settings, llm: LLMProvider, retriever: Retriever, cache: DiskCache | None = None):
        self.settings = settings
        self.llm = llm
        self.retriever = retriever
        self.cache = cache
        self.prompt = load_prompt(settings.prompts_dir, "triage_v1.md")

    def run(self, ticket: TicketInput) -> TriageOutput:
        start = time.perf_counter()
        pre = _preprocess(ticket)

        retrieved = self.retriever.search(
            pre["clean_text"],
            top_k=self.settings.retrieval_top_k,
            min_score=0.0,  # score threshold applied post-hoc so we can log/flag low confidence explicitly
            product_filter=pre["detected_product"],
        )
        strong_matches = [r for r in retrieved if r.score >= self.settings.retrieval_min_score]

        user_prompt = _build_prompt(ticket, strong_matches, self.prompt.full_text)

        cache_key = None
        cached = None
        if self.cache:
            cache_key = self.cache.make_key(
                "triage", self.prompt.version, ticket.model_dump(), [r.chunk.chunk_id for r in strong_matches]
            )
            cached = self.cache.get(cache_key)

        if cached:
            raw_text = cached["text"]
            model_name = cached["model_name"]
            tokens_used = cached["tokens_used"]
            call_latency_ms = 0.0
            logger.info("triage_cache_hit", key=cache_key)
            parsed = self._parse_llm_json(raw_text)
        else:
            try:
                response = self.llm.generate(
                    system_prompt=self.prompt.full_text,
                    user_prompt=user_prompt,
                    temperature=self.settings.llm_temperature_triage,
                    max_tokens=self.settings.llm_max_tokens_triage,
                    context={
                        "task": "triage",
                        "subject": ticket.subject,
                        "body": ticket.body,
                        "product": pre["detected_product"],
                        "product_area": None,
                        "kb_matches": [
                            {
                                "product": r.chunk.product_hint,
                                "score": r.score,
                                "section_heading": r.chunk.section_heading,
                            }
                            for r in strong_matches
                        ],
                        "min_retrieval_score": self.settings.retrieval_min_score,
                    },
                )
            except LLMError as exc:
                logger.error("triage_llm_failed", error=str(exc))
                raise

            raw_text = response.text
            model_name = response.model_name
            tokens_used = response.tokens_used
            call_latency_ms = response.latency_ms

            parsed = self._parse_llm_json(raw_text)

            # Only cache once we know the response actually parses —
            # caching a truncated/malformed response would otherwise make
            # every subsequent call for this ticket replay the same broken
            # payload from disk until the cache directory is cleared.
            if self.cache and cache_key and parsed is not None:
                self.cache.set(cache_key, {"text": raw_text, "model_name": model_name, "tokens_used": tokens_used})

        if parsed is None:
            raise TriageGenerationError(
                "LLM response could not be parsed as JSON even after the provider's "
                "truncation-retry. See the 'triage_json_parse_failed' log entry for the raw payload."
            )

        kb_matches = [
            KBMatch(
                source_file=r.chunk.source_file,
                section_heading=r.chunk.section_heading,
                score=r.score,
                snippet=r.chunk.text[:280],
            )
            for r in strong_matches
        ]

        total_latency_ms = (time.perf_counter() - start) * 1000

        try:
            output = TriageOutput(
                product=parsed.get("product") or pre["detected_product"] or "Unknown",
                product_area=parsed.get("product_area") or "General",
                category=Category(parsed.get("category", "How-To")),
                urgency=Urgency(parsed.get("urgency", "P3")),
                confidence=float(parsed.get("confidence", 0.5)),
                reasoning=parsed.get("reasoning", ""),
                matching_kb_articles=kb_matches,
                retrieval_confidence_note=parsed.get("retrieval_confidence_note"),
                recommended_team=parsed.get("recommended_team", "Tier-1 Support"),
                draft_first_response=parsed.get("draft_first_response", ""),
                prompt_version=self.prompt.version,
                model_name=model_name,
                latency_ms=round(total_latency_ms, 2),
                tokens_used=tokens_used,
            )
        except (ValidationError, ValueError) as exc:
            logger.error("triage_output_validation_failed", error=str(exc), raw=raw_text[:500])
            raise

        logger.info(
            "triage_complete",
            urgency=output.urgency.value,
            category=output.category.value,
            confidence=output.confidence,
            latency_ms=output.latency_ms,
            kb_hits=len(kb_matches),
        )
        return output

    @staticmethod
    def _parse_llm_json(raw_text: str) -> dict | None:
        """Parse the LLM's JSON response, tolerating stray markdown fences.
        Returns None (not `{}`) on failure — a deliberate sentinel the
        caller must treat as a hard error, not "no fields were present".
        """
        text = raw_text.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.startswith("json"):
                text = text[4:]
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            logger.error("triage_json_parse_failed", error=str(exc), raw=raw_text[:800])
            return None
