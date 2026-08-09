"""Chroma vector store for the knowledge-base retriever.

Chroma provides the vector store itself — collection storage, the HNSW
cosine-similarity index, and metadata filtering. The embeddings fed into it
come from `app.retrieval.embeddings` (Gemini semantic embeddings by
default, or a deterministic offline hashing embedding for tests/CI and as
a fallback) — see that module's docstring for why. Neither path uses
TF-IDF: there is no document-frequency weighting or corpus-fit vocabulary
anywhere in this retrieval stack.

Embeddings are computed once, not on every process start. `Retriever` uses
a `PersistentClient` backed by `.cache/chroma/` and guards the (re)embed
step with a content hash of `(embedding backend, embedding config, every
chunk's id + text)`. On a cold start (or whenever the KB or the embedding
backend actually changes), it embeds and persists to disk. On every
subsequent start with unchanged KB content and unchanged backend, it loads
the existing on-disk collection directly and skips embedding entirely —
this matters most with `GeminiEmbeddingFunction`, where re-embedding on
every restart would otherwise mean ~1 API call per KB chunk, every time.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config.settings import Settings
from app.retrieval.embeddings import GeminiEmbeddingFunction, HashingEmbeddingFunction
from app.retrieval.loader import KBChunk
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    chunk: KBChunk
    score: float


def _resolve_embedding_function(settings: Settings, force_hashing: bool = False):
    """Pick the embedding backend, mirroring the LLM provider pattern:
    Gemini is the production default, with an automatic, clearly-logged
    fallback to the offline hashing embedding if no key is configured — so
    retrieval never silently breaks and tests never need network access.
    """
    if force_hashing or settings.embedding_provider == "hashing":
        return HashingEmbeddingFunction(dims=settings.embedding_dims)

    if not settings.gemini_api_key:
        logger.warning("missing_api_key", provider="gemini_embeddings", fallback="hashing")
        return HashingEmbeddingFunction(dims=settings.embedding_dims)

    return GeminiEmbeddingFunction(
        api_key=settings.gemini_api_key,
        model=settings.gemini_embedding_model,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
        output_dimensionality=settings.embedding_dims,
    )


def _content_hash(chunks: list[KBChunk], embedding_function) -> str:
    """Hash of everything that should force a re-embed if it changes: the
    embedding backend + its config, and every chunk's id/text. Anything
    else changing (e.g. retrieval_top_k) must NOT invalidate this cache.
    """
    config = embedding_function.get_config() if hasattr(embedding_function, "get_config") else {}
    payload = {
        "embedding_name": embedding_function.name(),
        "embedding_config": config,
        "chunks": [[c.chunk_id, c.text] for c in chunks],
    }
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Retriever:
    """KB retriever backed by a Chroma collection.

    When `settings.enable_cache` is true (the default), the collection is
    stored on disk under `.cache/chroma/` and embeddings are only
    (re)computed when the content hash changes — i.e. once, not on every
    run. Set `ENABLE_CACHE=false` to force a fully in-memory
    `EphemeralClient` that always rebuilds (useful for isolated testing).
    """

    def __init__(
        self,
        chunks: list[KBChunk],
        embedding_function,
        settings: Settings,
        collection_name: str | None = None,
    ):
        self.chunks = chunks
        self.embedding_function = embedding_function
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        self._documents = [f"{c.section_heading} {c.text}" for c in chunks]

        backend_name = embedding_function.name() if hasattr(embedding_function, "name") else "unknown"
        collection_name = collection_name or f"kb_{backend_name}".replace(" ", "_").replace("/", "_")
        content_hash = _content_hash(chunks, embedding_function)

        # anonymized_telemetry=False disables Chroma's default phone-home
        # telemetry call — retrieval must stay fully offline-capable.
        chroma_settings = ChromaSettings(anonymized_telemetry=False)

        if settings.enable_cache:
            persist_dir = settings.cache_dir / "chroma"
            persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(persist_dir), settings=chroma_settings)
            self._state_path: Path | None = persist_dir / f"{collection_name}.state.json"
        else:
            self._client = chromadb.EphemeralClient(settings=chroma_settings)
            self._state_path = None

        self._collection = self._load_or_build(collection_name, content_hash)

    def _load_or_build(self, collection_name: str, content_hash: str):
        cached_hash = None
        if self._state_path and self._state_path.exists():
            try:
                cached_hash = json.loads(self._state_path.read_text()).get("content_hash")
            except (json.JSONDecodeError, OSError):
                cached_hash = None

        if cached_hash == content_hash:
            try:
                collection = self._client.get_collection(
                    name=collection_name, embedding_function=self.embedding_function
                )
                if collection.count() == len(self.chunks):
                    logger.info(
                        "kb_embeddings_reused",
                        backend=self.embedding_function.name(),
                        chunks=len(self.chunks),
                        collection=collection_name,
                    )
                    return collection
                logger.warning("kb_cache_count_mismatch", expected=len(self.chunks), actual=collection.count())
            except Exception as exc:  # noqa: BLE001 - any lookup failure just falls through to a rebuild
                logger.warning("kb_cache_lookup_failed", error=str(exc))

        return self._build(collection_name, content_hash)

    def _build(self, collection_name: str, content_hash: str):
        try:
            self._client.delete_collection(collection_name)
        except Exception:  # noqa: BLE001 - fine if it didn't exist yet
            pass

        collection = self._client.create_collection(
            name=collection_name,
            embedding_function=self.embedding_function,
            metadata={"hnsw:space": "cosine"},
        )

        if self.chunks:
            collection.add(
                ids=[c.chunk_id for c in self.chunks],
                documents=self._documents,
                metadatas=[
                    {
                        "source_file": c.source_file,
                        "section_heading": c.section_heading,
                        "product_hint": c.product_hint,
                    }
                    for c in self.chunks
                ],
            )

        if self._state_path:
            self._state_path.write_text(json.dumps({"content_hash": content_hash, "chunk_count": len(self.chunks)}))

        logger.info(
            "kb_embeddings_rebuilt",
            backend=self.embedding_function.name(),
            chunks=len(self.chunks),
            collection=collection_name,
        )
        return collection

    def search(
        self, query: str, top_k: int = 3, min_score: float = 0.0, product_filter: str | None = None
    ) -> list[RetrievedChunk]:
        if not self.chunks or not query or not query.strip():
            return []

        where = {"product_hint": {"$in": [product_filter, "General"]}} if product_filter else None

        # Overfetch past top_k since Chroma's `where` filter and our own
        # min_score cutoff are applied after the nearest-neighbour search.
        n_results = min(max(top_k * 4, top_k), len(self.chunks))
        raw = self._collection.query(
            query_texts=[query],
            n_results=n_results,
            where=where,
        )

        results: list[RetrievedChunk] = []
        ids = raw.get("ids", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        for chunk_id, distance in zip(ids, distances):
            score = round(max(0.0, 1.0 - float(distance)), 4)  # cosine distance -> similarity
            if score < min_score:
                continue
            results.append(RetrievedChunk(chunk=self._chunk_by_id[chunk_id], score=score))
            if len(results) >= top_k:
                break
        return results


def build_retriever(kb_dir: Path, settings: Settings, force_hashing: bool = False) -> Retriever:
    """`force_hashing=True` is used by the test suite and eval harness so
    they never depend on network access or a real Gemini key, regardless
    of local `.env` configuration — the same pattern used for the LLM
    provider itself.
    """
    from app.retrieval.loader import load_kb_chunks

    embedding_function = _resolve_embedding_function(settings, force_hashing=force_hashing)
    return Retriever(load_kb_chunks(kb_dir), embedding_function=embedding_function, settings=settings)
