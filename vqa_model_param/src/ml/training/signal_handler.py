"""Graceful-stop handling: SIGTERM / SIGINT / SIGUSR1 and stop-file polling.

Training must be interruptible at *safe optimizer boundaries*. This module
provides :class:`StopController`, which:

* installs signal handlers that set a threading event (SIGTERM / SIGINT, and
  SIGUSR1 where the platform supports it), and
* polls a stop-request file specified by the ``NOCAP_STOP_FILE`` environment
  variable so schedulers (SLURM) can request a clean checkpoint-and-exit.

The trainer checks :meth:`StopController.stop_requested` only between optimizer
steps, never mid-step.
"""

from __future__ import annotations

import os
import signal
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.logging_utils import get_logger

STOP_FILE_ENV = "NOCAP_STOP_FILE"
_logger = get_logger(__name__)


def get_stop_file(stop_file: Optional[str | os.PathLike[str]] = None) -> Optional[Path]:
    """Resolve the stop-request file path (argument > ``NOCAP_STOP_FILE`` env)."""

    candidate = stop_file or os.environ.get(STOP_FILE_ENV)
    if not candidate:
        return None
    return Path(candidate)


def is_stop_requested(stop_file: Optional[str | os.PathLike[str]] = None) -> bool:
    """Return True when the stop-request file exists."""

    path = get_stop_file(stop_file)
    return bool(path and path.exists())


class StopController:
    """Thread-safe stop signal aggregator (signals + stop file)."""

    def __init__(self, stop_file: Optional[str | os.PathLike[str]] = None) -> None:
        self.stop_file = get_stop_file(stop_file)
        self._event = threading.Event()
        self._received_signal: Optional[int] = None
        self._installed = False
        self._previous: Dict[int, Any] = {}

    # ---- signals ------------------------------------------------------ #
    def install(self) -> "StopController":
        """Install SIGTERM/SIGINT (and SIGUSR1 when available) handlers."""

        if self._installed:
            return self
        for signame in ("SIGTERM", "SIGINT", "SIGUSR1"):
            signum = getattr(signal, signame, None)
            if signum is None:
                continue  # SIGUSR1 is unavailable on Windows.
            try:
                self._previous[int(signum)] = signal.getsignal(signum)
                signal.signal(signum, self._handle)
            except (ValueError, OSError):  # pragma: no cover - non-main thread
                continue
        self._installed = True
        return self

    def restore(self) -> None:
        """Restore the previously installed signal handlers."""

        if not self._installed:
            return
        for signum, handler in self._previous.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, OSError):  # pragma: no cover - defensive
                continue
        self._previous.clear()
        self._installed = False

    def _handle(self, signum: int, frame: Any) -> None:  # pragma: no cover - signal context
        self._received_signal = int(signum)
        self._event.set()
        _logger.warning("Received signal %s; requesting graceful stop.", signum)

    # ---- querying ----------------------------------------------------- #
    def request_stop(self, reason: str = "") -> None:
        if reason:
            _logger.info("Stop requested: %s", reason)
        self._event.set()

    def stop_requested(self) -> bool:
        """Return True if a stop was requested via signal or stop file."""

        if self._event.is_set():
            return True
        if self.stop_file is not None and self.stop_file.exists():
            _logger.warning("Stop file detected at %s; requesting graceful stop.", self.stop_file)
            self._event.set()
            return True
        return False

    @property
    def received_signal(self) -> Optional[int]:
        return self._received_signal

    @property
    def reason(self) -> str:
        if self._received_signal is not None:
            try:
                return signal.Signals(self._received_signal).name
            except ValueError:  # pragma: no cover - defensive
                return f"signal:{self._received_signal}"
        if self._event.is_set():
            return "stop_file_or_explicit"
        return ""

    def clear(self) -> None:
        self._event.clear()
        self._received_signal = None


__all__ = ["StopController", "get_stop_file", "is_stop_requested", "STOP_FILE_ENV"]
