"""
utils.py - Shared helpers: logging setup, CSV / JSON I/O, timing decorator.
"""

import csv
import json
import logging
import time
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path
from typing import Any

# ── Logging ───────────────────────────────────────────────────────────────────

def get_logger(name: str) -> logging.Logger:
    """Return a consistently configured logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter(
            "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


logger = get_logger(__name__)


# ── File I/O ──────────────────────────────────────────────────────────────────

def ensure_dir(path: Path) -> None:
    """Create directory (and parents) if it doesn't exist."""
    path.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, filepath: Path) -> None:
    """Serialise *data* to JSON at *filepath*."""
    ensure_dir(filepath.parent)
    with open(filepath, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("Saved JSON → %s", filepath)


def load_json(filepath: Path) -> Any:
    """Deserialise JSON from *filepath*."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(rows: list[dict], filepath: Path) -> None:
    """Write list-of-dicts to CSV."""
    if not rows:
        logger.warning("save_csv: nothing to write.")
        return
    ensure_dir(filepath.parent)
    with open(filepath, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Saved CSV  → %s  (%d rows)", filepath, len(rows))


def load_csv(filepath: Path) -> list[dict]:
    """Read CSV to list-of-dicts."""
    with open(filepath, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


# ── Cache helpers ─────────────────────────────────────────────────────────────

def is_cache_fresh(filepath: Path, ttl_seconds: int) -> bool:
    """Return True if *filepath* exists and is younger than *ttl_seconds*."""
    if not filepath.exists():
        return False
    age = time.time() - filepath.stat().st_mtime
    return age < ttl_seconds


# ── Timing decorator ──────────────────────────────────────────────────────────

def timeit(func):
    """Log the elapsed time of any function call."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info("%s finished in %.2f s", func.__qualname__, elapsed)
        return result
    return wrapper


# ── Misc ──────────────────────────────────────────────────────────────────────

def utc_now_str() -> str:
    """Return current UTC time as an ISO-8601 string (safe for filenames)."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def epoch_to_dt(epoch: float) -> datetime:
    """Convert a UNIX timestamp to a timezone-aware UTC datetime."""
    return datetime.fromtimestamp(epoch, tz=timezone.utc)
