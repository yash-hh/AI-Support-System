"""Structured logging helpers.

Every log line is emitted as JSON-shaped key/value pairs (via a thin wrapper
over stdlib `logging`) so logs are greppable / ingestible by a log
aggregator in production, while `RichHandler` keeps local dev output
readable.
"""
from __future__ import annotations

import json
import logging
from functools import lru_cache

from rich.logging import RichHandler


class _KVLogger:
    """Wraps stdlib Logger to accept structured key=value fields."""

    def __init__(self, logger: logging.Logger):
        self._logger = logger

    def _emit(self, level: int, event: str, **fields):
        if fields:
            suffix = json.dumps(fields, default=str)
            self._logger.log(level, f"{event} | {suffix}")
        else:
            self._logger.log(level, event)

    def debug(self, event: str, **fields):
        self._emit(logging.DEBUG, event, **fields)

    def info(self, event: str, **fields):
        self._emit(logging.INFO, event, **fields)

    def warning(self, event: str, **fields):
        self._emit(logging.WARNING, event, **fields)

    def error(self, event: str, **fields):
        self._emit(logging.ERROR, event, **fields)


@lru_cache
def _configure_root(level: str = "INFO") -> None:
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


def get_logger(name: str, level: str = "INFO") -> _KVLogger:
    _configure_root(level)
    return _KVLogger(logging.getLogger(name))
