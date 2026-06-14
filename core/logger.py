"""
Central logging module for the RAG chatbot.
Writes to both a file (logs/rag_chatbot.log) and exposes logs for the Streamlit UI.
"""
import logging
import os
from datetime import datetime
from pathlib import Path

# ── Log directory ────────────────────────────────────────────────────────────
LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / "rag_chatbot.log"

# ── In-memory buffer so Streamlit can read them ──────────────────────────────
_log_records: list[dict] = []

class _BufferHandler(logging.Handler):
    """Keeps the last N log records in memory for the Streamlit log viewer."""
    MAX = 200

    def emit(self, record: logging.LogRecord):
        _log_records.append({
            "time":    datetime.fromtimestamp(record.created).strftime("%H:%M:%S"),
            "level":   record.levelname,
            "module":  record.module,
            "message": self.format(record),
        })
        if len(_log_records) > self.MAX:
            _log_records.pop(0)


def get_logger(name: str) -> logging.Logger:
    """Return a named logger with file + buffer handlers attached."""
    logger = logging.getLogger(name)
    if logger.handlers:          # already configured
        return logger

    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    # In-memory buffer handler
    bh = _BufferHandler()
    bh.setLevel(logging.DEBUG)
    bh.setFormatter(logging.Formatter("%(message)s"))

    logger.addHandler(fh)
    logger.addHandler(ch)
    logger.addHandler(bh)

    return logger


def get_recent_logs(n: int = 50) -> list[dict]:
    """Return the last n log records for display in the UI."""
    return _log_records[-n:]


def clear_logs():
    _log_records.clear()
