"""Loads versioned prompt files from app/prompts/ and extracts metadata."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_VERSION_RE = re.compile(r"\*\*Prompt Version:\*\*\s*`([^`]+)`")


@dataclass(frozen=True)
class LoadedPrompt:
    version: str
    full_text: str


@lru_cache
def load_prompt(prompts_dir: Path, filename: str) -> LoadedPrompt:
    path = Path(prompts_dir) / filename
    text = path.read_text(encoding="utf-8")
    match = _VERSION_RE.search(text)
    version = match.group(1) if match else filename.replace(".md", "")
    return LoadedPrompt(version=version, full_text=text)
