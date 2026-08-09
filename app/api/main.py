"""FastAPI application — the REST surface for Tasks 1 and 2, plus the eval
harness trigger and a health check."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from app.config.settings import get_settings
from app.evaluation.runner import run_and_write_reports
from app.llm.base import LLMError
from app.llm.factory import get_llm_provider
from app.models.account import AccountSummaryOutput
from app.models.ticket import TicketInput, TriageOutput
from app.retrieval.index import build_retriever
from app.summarizer.pipeline import AccountNotFoundError, AccountSummaryPipeline, SummaryGenerationError
from app.triage.pipeline import TriageGenerationError, TriagePipeline
from app.utils.caching import DiskCache
from app.utils.logging import get_logger

logger = get_logger(__name__)
settings = get_settings()

app = FastAPI(
    title="AI Support & TAM Platform",
    description="Ticket triage, account health summarisation, and eval harness for support/TAM teams.",
    version="1.0.0",
)

_llm = get_llm_provider(settings)
_retriever = build_retriever(settings.kb_dir, settings)
_cache = DiskCache(settings.cache_dir, enabled=settings.enable_cache)

triage_pipeline = TriagePipeline(settings, _llm, _retriever, cache=_cache)
summary_pipeline = AccountSummaryPipeline(settings, _llm, cache=_cache)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "llm_provider": settings.llm_provider,
        "llm_effective": _llm.name,
        "kb_chunks_indexed": len(_retriever.chunks),
    }


@app.post("/triage", response_model=TriageOutput)
def triage(ticket: TicketInput) -> TriageOutput:
    try:
        return triage_pipeline.run(ticket)
    except TriageGenerationError as exc:
        logger.error("api_triage_generation_error", error=str(exc))
        raise HTTPException(status_code=502, detail=f"Triage generation failed: {exc}") from exc
    except LLMError as exc:
        logger.error("api_triage_llm_error", error=str(exc))
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("api_triage_unexpected_error", error=str(exc))
        raise HTTPException(status_code=500, detail="Internal error during triage.") from exc


@app.post("/account-summary", response_model=AccountSummaryOutput)
def account_summary(account_id: str, window_days: int = 90) -> AccountSummaryOutput:
    try:
        return summary_pipeline.run(account_id, window_days=window_days)
    except AccountNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except SummaryGenerationError as exc:
        logger.error("api_summary_generation_error", error=str(exc))
        raise HTTPException(status_code=502, detail=f"Summary generation failed: {exc}") from exc
    except LLMError as exc:
        logger.error("api_summary_llm_error", error=str(exc))
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}") from exc
    except Exception as exc:  # noqa: BLE001
        logger.error("api_summary_unexpected_error", error=str(exc))
        raise HTTPException(status_code=500, detail="Internal error during summarisation.") from exc


@app.post("/evaluate")
def evaluate(use_mock: bool = True) -> JSONResponse:
    """Runs the full eval harness synchronously and writes eval_report.{json,md}.

    Defaults to the offline mock provider so hitting this endpoint never
    costs API tokens by accident; pass `use_mock=false` to evaluate the
    live configured provider.
    """
    report = run_and_write_reports(settings, Path("eval"), use_mock=use_mock)
    return JSONResponse(content=report.model_dump(mode="json"))
