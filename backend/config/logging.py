"""
Astra AI - Structured Logging System

Replaces bare print() with structured, async-safe logging.
Supports JSON output for production log aggregation systems.
"""

from __future__ import annotations

import sys
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from backend.config.settings import get_settings, LogLevel


# ── Formatters ─────────────────────────────────────────────────────────
class JsonFormatter(logging.Formatter):
    """JSON log formatter for production log aggregation."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "line": record.lineno,
        }
        if hasattr(record, "extra") and record.extra:
            log_entry.update(record.extra)
        if record.exc_info and record.exc_info[0]:
            log_entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_entry, default=str)


class ColoredFormatter(logging.Formatter):
    """Colorized terminal formatter for development."""

    COLORS = {
        "DEBUG": "\033[36m",      # Cyan
        "INFO": "\033[32m",       # Green
        "WARNING": "\033[33m",    # Yellow
        "ERROR": "\033[31m",      # Red
        "CRITICAL": "\033[41m",   # Red background
    }
    RESET = "\033[0m"

    def format(self, record: logging.LogRecord) -> str:
        level_color = self.COLORS.get(record.levelname, "")
        record.levelname = f"{level_color}{record.levelname:8}{self.RESET}"
        record.name = f"\033[37m{record.name}\033[0m"
        # Add timestamp
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S.%f")[:12]
        record.asctime = f"\033[90m{ts}\033[0m"
        return super().format(record)


# ── Logger Factory ─────────────────────────────────────────────────────
_LOG_INITIALIZED = False


def setup_logging() -> None:
    """Initialize the root logger with the configured format."""
    global _LOG_INITIALIZED
    if _LOG_INITIALIZED:
        return
    _LOG_INITIALIZED = True

    settings = get_settings()
    level = getattr(logging, settings.log_level.value, logging.INFO)

    # Root logger
    root = logging.getLogger()
    root.setLevel(level)

    # Clear existing handlers
    root.handlers.clear()

    # Console handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)

    if settings.log_json:
        formatter = JsonFormatter()
    else:
        formatter = ColoredFormatter(
            fmt="%(asctime)s %(levelname)s %(name)s | %(message)s"
        )

    handler.setFormatter(formatter)
    root.addHandler(handler)

    # Set third-party loggers to WARNING to reduce noise
    for noisy in ("httpx", "httpcore", "urllib3", "aiosqlite", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    root.info("Logging initialized [level=%s, json=%s]",
              settings.log_level.value, settings.log_json)


def get_logger(name: str) -> logging.Logger:
    """Get a named logger instance."""
    if not _LOG_INITIALIZED:
        setup_logging()
    return logging.getLogger(name)


# ── Utility decorator for timing ───────────────────────────────────────
import asyncio
from functools import wraps
from time import perf_counter


def timed(name: Optional[str] = None):
    """Decorator to log execution time of async functions."""
    def decorator(func):
        log = get_logger(name or func.__module__)

        if asyncio.iscoroutinefunction(func):
            @wraps(func)
            async def async_wrapper(*args, **kwargs):
                start = perf_counter()
                try:
                    result = await func(*args, **kwargs)
                    elapsed = (perf_counter() - start) * 1000
                    log.debug("%s completed in %.1fms", func.__name__, elapsed)
                    return result
                except Exception as e:
                    elapsed = (perf_counter() - start) * 1000
                    log.error("%s failed after %.1fms: %s",
                              func.__name__, elapsed, e)
                    raise
            return async_wrapper
        else:
            @wraps(func)
            def sync_wrapper(*args, **kwargs):
                start = perf_counter()
                try:
                    result = func(*args, **kwargs)
                    elapsed = (perf_counter() - start) * 1000
                    log.debug("%s completed in %.1fms", func.__name__, elapsed)
                    return result
                except Exception as e:
                    elapsed = (perf_counter() - start) * 1000
                    log.error("%s failed after %.1fms: %s",
                              func.__name__, elapsed, e)
                    raise
            return sync_wrapper

    return decorator
