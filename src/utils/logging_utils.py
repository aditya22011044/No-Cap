"""Structured logging helpers."""

from __future__ import annotations

import logging
import sys
from typing import Optional

_CONFIGURED = False
_DEFAULT_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configure_logging(level: str | int = "INFO", *, force: bool = False) -> None:
    """Configure the root logger once per process."""

    global _CONFIGURED
    if _CONFIGURED and not force:
        return
    if isinstance(level, str):
        level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter(_DEFAULT_FORMAT))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)
    _CONFIGURED = True


def get_logger(name: str, level: Optional[str | int] = None) -> logging.Logger:
    """Return a namespaced logger, configuring logging on first use."""

    configure_logging()
    logger = logging.getLogger(name)
    if level is not None:
        logger.setLevel(getattr(logging, level.upper(), logging.INFO) if isinstance(level, str) else level)
    return logger
