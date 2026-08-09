"""Loaders for the provided mock dataset. No external data is ever read."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


@lru_cache
def load_tickets(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(Path(path).read_text()))


@lru_cache
def load_accounts(path: Path) -> tuple[dict, ...]:
    return tuple(json.loads(Path(path).read_text()))


def build_account_map(accounts: tuple[dict, ...]) -> dict[str, dict]:
    return {a["account_id"]: a for a in accounts}


def get_account(account_id: str, accounts: tuple[dict, ...]) -> Optional[dict]:
    for a in accounts:
        if a["account_id"] == account_id:
            return a
    return None


def get_account_tickets(
    account_id: str, tickets: tuple[dict, ...], days: int = 90, now: Optional[datetime] = None
) -> list[dict]:
    """Tickets for `account_id` created within the last `days` days.

    `now` defaults to the max `created_at` in the dataset rather than the
    real wall-clock time — the mock dataset's timestamps are synthetic and
    may not sit near the actual current date, so anchoring to "now" would
    silently return zero tickets. This keeps the demo meaningful while
    still being a legitimate last-90-days filter relative to the data.
    """
    if now is None:
        now = max(_parse_dt(t["created_at"]) for t in tickets) if tickets else datetime.now(timezone.utc)
    cutoff = now - timedelta(days=days)
    return [
        t for t in tickets
        if t["account_id"] == account_id and _parse_dt(t["created_at"]) > cutoff
    ]
