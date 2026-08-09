# AI Support & TAM Platform

Production-style internal AI tooling for Technical Support and Technical
Account Management teams: an intelligent ticket triage agent, a TAM
account health summariser, and the evaluation harness that keeps both
honest. Built for the US Delivery Internship technical task round.

> **LLM provider:** [Gemini](https://ai.google.dev) (`gemini-2.5-pro`) is
> the default production provider. The system also runs fully offline
> against a deterministic **mock provider** with zero API key required —
> this is what `pytest` and the eval harness use, and what `python main.py`
> falls back to automatically if no `GEMINI_API_KEY` is set.

---

## Architecture

```
                         ┌─────────────────────────┐
 Raw Ticket ───────────► │   1. Preprocessing        │
                         │   (normalize, detect      │
                         │    product mention)        │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │   2. Retriever              │
                         │   Chroma vector store         │
                         │   (app/retrieval)             │
                         └────────────┬─────────────┘
                                      │ top-k chunks + scores
                         ┌────────────▼─────────────┐
                         │   3. Prompt Builder          │
                         │   (app/prompts/triage_v1.md)  │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │   4. LLM (Gemini / mock)      │
                         │   (app/llm)                    │
                         └────────────┬─────────────┘
                                      │ raw JSON text
                         ┌────────────▼─────────────┐
                         │   5. Parse + Pydantic          │
                         │   validation (fail-safe)        │
                         └────────────┬─────────────┘
                                      │
                         ┌────────────▼─────────────┐
                         │   6. TriageOutput               │
                         │   (+ draft first response)       │
                         └────────────┬─────────────┘
                                      │
                             FastAPI  ▼  /triage
```

The account summariser (Task 2) follows the same shape, minus retrieval-
by-default: `Account ID → load account + last-90d tickets → prompt builder
→ LLM (temperature≈0) → parse → deterministic evidence-grounding filter →
AccountSummaryOutput`.

The evaluation harness (Task 3) drives both pipelines through a fixed
dataset and scores each result with rule-based checks + an LLM-as-judge:

```
TestCase[] → EvalRunner → { rule-based validators, LLM-as-judge } →
TestResult[] → EvalReport → eval_report.json / eval_report.md
```

---

## Project Structure

```
ai-support-system/
├── app/
│   ├── api/main.py            # FastAPI app: /triage /account-summary /evaluate /health
│   ├── triage/pipeline.py     # Task 1 orchestration
│   ├── summarizer/pipeline.py # Task 2 orchestration
│   ├── retrieval/             # KB loader (chunking) + Chroma vector store + embeddings
│   ├── llm/                   # Provider-agnostic LLM interface: Gemini/OpenAI/Anthropic/Mock
│   ├── prompts/                # Versioned prompt files (.md) + loader
│   ├── evaluation/             # Task 3: dataset, judge, runner
│   ├── models/                 # Pydantic schemas for every task
│   ├── utils/                  # logging, disk cache, data loading
│   └── config/settings.py     # env-driven configuration (no hardcoded secrets)
├── knowledge-base/             # Provided markdown KB (retrieval corpus)
├── data/                       # Provided tickets.json / accounts.json
├── tests/                      # pytest suite (offline, mock provider)
├── examples/                   # sample tickets + sample eval report
├── eval/                       # eval_report.json / eval_report.md (generated)
├── streamlit_app.py            # Bonus: thin UI over Tasks 1 & 2 + eval tab
├── main.py                     # Single entry point: demos all 3 tasks
├── requirements.txt
├── .env.example
├── design_note.md              # Task 4
└── README.md
```

---

## Features

- **Task 1 — Ticket Triage:** product/category/urgency classification with
  reasoning, grounded KB citations (never fabricated), confidence
  scoring, recommended responder team, and a draft first response.
- **Task 2 — Account Health Summariser:** executive summary, open risks,
  escalation signals, and churn indicators — every flagged item carries a
  verbatim quote, enforced by a deterministic post-processing guardrail,
  not just a prompt instruction. Deterministic output (temperature 0.0).
- **Task 3 — Evaluation Harness:** 13 test cases (7 triage + 6 account
  summary) combining rule-based checks and LLM-as-judge scoring, including
  6 adversarial/edge cases (ambiguous tickets, no-KB-match, conflicting
  urgency signals, invalid account IDs, a live determinism check, and a
  hallucination/evidence-grounding check).
- **REST API** (FastAPI) with structured error handling.
- **Streamlit UI** (bonus) for non-technical demoing.
- **Provider-agnostic LLM layer** — Gemini by default, OpenAI/Anthropic
  supported, offline deterministic Mock provider as the default for tests/
  CI/first-run.
- **Chroma vector store for KB retrieval** — Gemini semantic embeddings by
  default, offline deterministic hashing embeddings (not TF-IDF) as the
  test/CI/no-key fallback.
- **Retry logic, timeouts, structured logging, disk caching, env-based
  config** — see `design_note.md` for the reasoning behind each.

---

## Installation

Requires Python 3.11+.

```bash
git clone <this-repo>
cd ai-support-system
pip install -r requirements.txt
cp .env.example .env
# then edit .env and set GEMINI_API_KEY=... to run live (optional — see below)
```

## Running

**Single entry-point demo** (runs Task 1, Task 2, and Task 3, prints
results, writes `eval/eval_report.{json,md}`):

```bash
python main.py
```

This works immediately with **no API key** — it falls back to the offline
mock provider automatically and logs a warning. Set `GEMINI_API_KEY` in
`.env` (and `LLM_PROVIDER=gemini`, the default) to run it against the real
model.

**REST API:**

```bash
uvicorn app.api.main:app --reload
# → http://127.0.0.1:8000/docs for interactive Swagger UI
```

**Streamlit UI (bonus):**

```bash
streamlit run streamlit_app.py
```

**Tests:**

```bash
pytest -q
```

**Evaluation harness directly:**

```bash
python -c "from app.config.settings import get_settings; from app.evaluation.runner import run_and_write_reports; from pathlib import Path; run_and_write_reports(get_settings(), Path('eval'))"
```

---

## API Endpoints

| Method | Path               | Description                                          |
|--------|---------------------|-------------------------------------------------------|
| GET    | `/health`           | Provider + KB index status.                            |
| POST   | `/triage`           | Body: `TicketInput` (subject, body, ...). Returns `TriageOutput`. |
| POST   | `/account-summary`  | Query params: `account_id`, optional `window_days`. Returns `AccountSummaryOutput`. |
| POST   | `/evaluate`         | Runs the eval harness (`use_mock` query param, default `true`). Returns `EvalReport`. |

Sample run — Task 1:

```bash
curl -s -X POST http://127.0.0.1:8000/triage \
  -H "Content-Type: application/json" \
  -d '{"subject": "Production DataBridge Pro down", "body": "All users blocked, ERR_CONNECTION_TIMEOUT since this morning."}'
```

Sample run — Task 2:

```bash
curl -s -X POST "http://127.0.0.1:8000/account-summary?account_id=ACC-3336"
```

---

## Evaluation Results

Latest run (offline mock provider — reproducible, zero cost; see
`examples/sample_eval_report.md` for a full snapshot, and re-run
`python main.py` to regenerate `eval/eval_report.md`):

| Task             | Count | Pass Rate | Avg Score |
|-------------------|-------|-----------|-----------|
| triage             | 7     | 100%      | 0.98      |
| account_summary    | 6     | 100%      | 1.00      |
| **Overall**        | **13**| **100%**  | **0.99**  |

6 of the 13 cases are adversarial (ambiguous tickets, no-KB-match,
conflicting urgency signals, an invalid account ID, a live
determinism re-run, and an evidence-grounding audit). Full per-test
breakdown is in `eval/eval_report.md` / `eval_report.json`.

## Prompt Design

Prompts are versioned markdown files in `app/prompts/`, each with an
explicit `Prompt Version`, role, instructions, output schema, constraints,
failure handling, examples, edge cases, and a changelog table:

- `triage_v1.md`
- `summarizer_v1.md`
- `judge_v1.md`

Every pipeline output carries its `prompt_version` so results are
traceable to the exact prompt that produced them (see `design_note.md` →
"Prompt Versioning").

## Trade-offs

The most consequential ones (full reasoning in `design_note.md`):

- **Chroma vector store with a two-tier embedding backend** — Gemini
  semantic embeddings (`gemini-embedding-001`) power retrieval in
  production; a fully offline, deterministic hashing-trick embedding
  (`app/retrieval/embeddings.py`, *not* TF-IDF — no corpus fitting, no
  document-frequency weighting) is the automatic fallback for tests, CI,
  and a key-less first run. Swapping either backend, or Chroma's storage
  mode (ephemeral → persistent/server), is isolated to
  `app/retrieval/index.py` and never touches callers.
- **Offline mock provider as the test/CI default, Gemini as the runtime
  default** — tests and the eval harness stay free, fast, and
  deterministic; a real key unlocks live behaviour with a one-line env
  change.
- **Retrieval always runs before the LLM call** — costs a little latency
  on every request, but removes an entire class of ungrounded/fabricated
  citations and makes the whole request cacheable.
- **A deterministic code-level guardrail (not just a prompt instruction)**
  strips any account-summary risk whose evidence quote isn't verbatim in
  the source data — the prompt says "never invent evidence," but the
  pipeline doesn't trust that alone.

## Demo Instructions (for the Loom walkthrough)

1. `python main.py` — shows all three tasks running end-to-end in the
   terminal, including the eval harness summary.
2. `uvicorn app.api.main:app --reload` → open `/docs`, run `/triage` and
   `/account-summary` live.
3. `streamlit run streamlit_app.py` → pick a sample ticket from the
   dataset, run triage; pick an at-risk account, generate its brief; run
   the eval harness from the UI.
4. Open `eval/eval_report.md` and walk through 2–3 test cases, including
   one adversarial one (e.g. `triage_no_kb_match`).
5. Point out `app/summarizer/pipeline.py::_enforce_evidence_grounding` as
   the concrete anti-hallucination guardrail.

## Screenshots

_Add Streamlit / Swagger UI screenshots here before submission._

## Future Improvements

See `design_note.md` → "Future Improvements" for the full list (neural
hybrid retrieval, PII redaction pass, real database instead of in-memory
JSON, streaming responses, production rate limiting, live LLM-as-judge by
default).

## Design Note

Task 4's full write-up (failure modes, latency/quality trade-off, PII
handling, scaling analysis, prompt versioning, evaluation philosophy,
caching, rate limiting, logging/observability, cost optimisation) lives in
[`design_note.md`](./design_note.md).
