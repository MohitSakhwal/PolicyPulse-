"""
logger.py — Shared structured logging setup for PolicyPulse.

Every module imports `get_logger(__name__)` instead of calling
`logging.getLogger` directly so that formatting and handler
configuration stay consistent across the entire application.
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import config


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured logger for the given module name.

    Uses a rotating file handler (5 MB cap, 3 backups) so log files
    don't grow unboundedly in long-running Streamlit sessions.
    Console output is kept at WARNING+ to avoid flooding the terminal
    during normal operation; the file captures everything at INFO+.
    """
    logger = logging.getLogger(name)

    # Guard against adding duplicate handlers if this function is called
    # multiple times in the same process (common in Streamlit hot-reloads).
    if logger.handlers:
        return logger

    logger.setLevel(getattr(logging, config.LOG_LEVEL, logging.INFO))

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # --- File handler -------------------------------------------------
    file_handler = RotatingFileHandler(
        filename=config.LOG_FILE,
        maxBytes=5 * 1024 * 1024,  # 5 MB per file
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(fmt)

    # --- Console handler ----------------------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
