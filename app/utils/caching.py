"""Minimal disk-backed cache.

Production systems would back this with Redis; the interface is kept small
on purpose so swapping the backend later is a one-file change. Caching is
keyed on a deterministic hash of (task, inputs, prompt_version, temperature)
so identical requests short-circuit the LLM call entirely — this is both a
cost optimisation and, for temperature=0 tasks like the account summariser,
a determinism guarantee.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional


class DiskCache:
    def __init__(self, cache_dir: Path, enabled: bool = True):
        self.cache_dir = cache_dir
        self.enabled = enabled
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(*parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]

    def get(self, key: str) -> Optional[dict]:
        if not self.enabled:
            return None
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())
        return None

    def set(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(value, default=str))
