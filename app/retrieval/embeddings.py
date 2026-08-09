"""Embedding functions used to populate the Chroma vector store.

Two implementations, chosen by `app.config.settings`:

* `GeminiEmbeddingFunction` — real semantic embeddings via the Gemini API
  (`gemini-embedding-001`), consistent with Gemini being this system's
  configured LLM provider. This is the default when `GEMINI_API_KEY` is
  set.

* `HashingEmbeddingFunction` — a fully offline, deterministic fallback
  used automatically by tests/CI and whenever no Gemini key is configured,
  so the system never crashes or silently degrades to no-retrieval. This
  is a feature-hashing embedding (the "hashing trick"): every text is
  encoded independently by hashing its word and word-bigram tokens into a
  fixed-size vector and L2-normalizing — there is no corpus-level fitting
  and no document-frequency weighting, which is what distinguishes it from
  TF-IDF. It's a legitimate, well-established lightweight embedding
  technique (the same idea behind Vowpal Wabbit and scikit-learn's
  `HashingVectorizer`), just implemented directly here so the retrieval
  layer has zero non-Chroma dependencies.

Both implement Chroma's `EmbeddingFunction` protocol, so `Retriever`
(`app/retrieval/index.py`) doesn't need to know which one is active.
"""
from __future__ import annotations

import hashlib
import math
import re

import requests
from chromadb import Documents, EmbeddingFunction, Embeddings

from app.utils.logging import get_logger

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# A small stopword list — pure function words plus a handful of
# support-ticket filler words ("help", "issue", "please", ...) that
# appear in nearly every ticket regardless of topic. Filtering them out of
# the hashing embedding (not out of the triage keyword heuristics, which
# are unaffected) meaningfully improves how well this offline fallback
# discriminates topically-relevant KB chunks from generic overlap.
_STOPWORDS = frozenset(
    """
    a an the this that these those is are was were be been being
    to of in on at for with from by as it its it's and or but if then
    so not no do does did doing have has had having i we you they he she
    them us our your their my me him her can could would should will
    just also very really please thanks thank hi hello help issue problem
    would like want need using use used get getting got please advise
    urgent urgently asap
    """.split()
)


class GeminiEmbeddingFunction(EmbeddingFunction):
    """Real semantic embeddings via the Gemini API `embedContent` endpoint."""

    def __init__(self, api_key: str, model: str = "gemini-embedding-001", timeout: float = 30.0,
                 max_retries: int = 2, output_dimensionality: int = 768):
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.output_dimensionality = output_dimensionality

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(text) for text in input]

    def _embed_one(self, text: str) -> list[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent?key={self.api_key}"
        payload = {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text}]},
            "outputDimensionality": self.output_dimensionality,
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, timeout=self.timeout)
                if resp.status_code != 200:
                    raise RuntimeError(f"Gemini embed HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                return data["embedding"]["values"]
            except (requests.exceptions.RequestException, RuntimeError, KeyError) as exc:
                last_exc = exc
                logger.warning("gemini_embedding_retry", attempt=attempt + 1, error=str(exc))
        raise RuntimeError(f"Gemini embedding failed after {self.max_retries + 1} attempts: {last_exc}")

    @staticmethod
    def name() -> str:
        return "gemini-embedding"

    def get_config(self) -> dict:
        return {"model": self.model, "output_dimensionality": self.output_dimensionality}

    @staticmethod
    def build_from_config(config: dict) -> "GeminiEmbeddingFunction":
        from app.config.settings import get_settings

        settings = get_settings()
        return GeminiEmbeddingFunction(
            api_key=settings.gemini_api_key or "",
            model=config.get("model", "gemini-embedding-001"),
            output_dimensionality=config.get("output_dimensionality", 768),
        )


class HashingEmbeddingFunction(EmbeddingFunction):
    """Deterministic, offline, corpus-independent embedding via the hashing
    trick over unigrams + bigrams. Not TF-IDF: no vocabulary is fit and no
    document-frequency statistics are used — each text is embedded
    identically regardless of what else is (or isn't) in the collection,
    which is exactly what makes this safe as the default for tests/CI and
    as a graceful fallback when no Gemini key is configured.
    """

    def __init__(self, dims: int = 384):
        self.dims = dims

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed_one(text) for text in input]

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        tokens = [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]
        grams = list(tokens) + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]
        for gram in grams:
            digest = hashlib.sha256(gram.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dims
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @staticmethod
    def name() -> str:
        return "hashing-offline-v1"

    def get_config(self) -> dict:
        return {"dims": self.dims}

    @staticmethod
    def build_from_config(config: dict) -> "HashingEmbeddingFunction":
        return HashingEmbeddingFunction(dims=config.get("dims", 384))
