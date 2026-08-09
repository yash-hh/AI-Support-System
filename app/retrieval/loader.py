"""Markdown knowledge-base loader and chunker.

Chunking strategy (per DATA_SCHEMA.md's recommendation):
  * Split each document on `---` horizontal rules (major section boundaries).
  * Within a section, track the nearest heading as metadata for citation and
    retrieval filtering.
  * Never index whole documents as a single chunk — this keeps retrieved
    context small and relevant instead of stuffing entire files into the
    prompt.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KBChunk:
    chunk_id: str
    source_file: str
    section_heading: str
    product_hint: str
    text: str


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.*)$", re.MULTILINE)


def _infer_product_hint(source_file: str, heading: str) -> str:
    stem = Path(source_file).stem.lower()
    known_products = {
        "databridge-pro": "DataBridge Pro",
        "cloudsync": "CloudSync",
        "analyticshub": "AnalyticsHub",
        "securevault": "SecureVault",
        "workflowengine": "WorkflowEngine",
    }
    for key, product in known_products.items():
        if key in stem:
            return product
    return "General"


def load_kb_chunks(kb_dir: Path) -> list[KBChunk]:
    chunks: list[KBChunk] = []
    md_files = sorted(Path(kb_dir).rglob("*.md"))

    for md_path in md_files:
        rel_path = str(md_path.relative_to(Path(kb_dir).parent))
        raw = md_path.read_text(encoding="utf-8")
        sections = [s.strip() for s in raw.split("\n---\n") if s.strip()]

        for section_idx, section in enumerate(sections):
            headings = _HEADING_RE.findall(section)
            heading_text = headings[-1][1].strip() if headings else md_path.stem.replace("-", " ").title()
            product_hint = _infer_product_hint(str(md_path), heading_text)

            # Further split large sections by sub-heading so a single chunk
            # stays focused (avoids "stuffing" whole documents).
            sub_chunks = re.split(r"(?=^###\s+)", section, flags=re.MULTILINE)
            for sub_idx, sub in enumerate(sub_chunks):
                sub = sub.strip()
                if not sub or len(sub) < 30:
                    continue
                sub_heading_match = _HEADING_RE.search(sub)
                sub_heading = sub_heading_match.group(2).strip() if sub_heading_match else heading_text
                chunks.append(
                    KBChunk(
                        chunk_id=f"{md_path.stem}-{section_idx}-{sub_idx}",
                        source_file=rel_path,
                        section_heading=sub_heading,
                        product_hint=product_hint,
                        text=sub,
                    )
                )
    return chunks
