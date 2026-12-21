"""Disk-space and quota monitoring with configurable thresholds.

Thresholds come from ``configs/storage.yaml`` (``storage.warn_free_gb_below`` and
``storage.hard_stop_free_gb_below``). Quota reporting is best-effort via the
``quota`` command when present.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Optional

from src.utils.config import Config, load_config
from src.utils.io import human_bytes
from src.utils.paths import get_paths

__all__ = ["StorageMonitor"]


@dataclass
class StorageMonitor:
    """Report free/total space and enforce warn/hard-stop thresholds."""

    path: Optional[str] = None
    warn_free_gb: float = 10.0
    hard_stop_free_gb: float = 2.0

    def __post_init__(self) -> None:
        if self.path is None:
            self.path = str(get_paths().root)

    @classmethod
    def from_config(cls, config: Optional[Config] = None, *, path: Optional[str] = None) -> "StorageMonitor":
        """Build a monitor from ``configs/storage.yaml`` thresholds."""

        cfg = config
        if cfg is None:
            try:
                cfg = load_config("storage")
            except Exception:  # noqa: BLE001 - config is optional here
                cfg = None
        warn = float(cfg.get("storage.warn_free_gb_below", 10) or 10) if cfg else 10.0
        hard = float(cfg.get("storage.hard_stop_free_gb_below", 2) or 2) if cfg else 2.0
        return cls(path=path, warn_free_gb=warn, hard_stop_free_gb=hard)

    # ---- Raw usage ---------------------------------------------------------
    def disk_usage(self, path: Optional[str] = None) -> dict[str, Any]:
        """Return total/used/free bytes for the filesystem backing ``path``."""

        target = path or self.path or "."
        usage = shutil.disk_usage(target)
        return {
            "path": target,
            "total_bytes": usage.total,
            "used_bytes": usage.used,
            "free_bytes": usage.free,
            "total_human": human_bytes(usage.total),
            "used_human": human_bytes(usage.used),
            "free_human": human_bytes(usage.free),
        }

    def free_gb(self, path: Optional[str] = None) -> float:
        return self.disk_usage(path)["free_bytes"] / (1024**3)

    def total_gb(self, path: Optional[str] = None) -> float:
        return self.disk_usage(path)["total_bytes"] / (1024**3)

    def quota(self) -> dict[str, Any]:
        """Best-effort filesystem quota via ``quota -s``."""

        try:
            completed = subprocess.run(
                ["quota", "-s"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return {
                "available": completed.returncode == 0,
                "output": (completed.stdout or "").strip(),
                "error": (completed.stderr or "").strip() or None,
            }
        except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
            return {"available": False, "output": "", "error": str(exc)}

    # ---- Threshold logic ---------------------------------------------------
    def check(self, path: Optional[str] = None) -> dict[str, Any]:
        """Return a status report: ``ok`` | ``warn`` | ``hard_stop``."""

        usage = self.disk_usage(path)
        free_gb = usage["free_bytes"] / (1024**3)
        if free_gb < self.hard_stop_free_gb:
            status = "hard_stop"
        elif free_gb < self.warn_free_gb:
            status = "warn"
        else:
            status = "ok"
        return {
            "status": status,
            "free_gb": round(free_gb, 3),
            "free_human": usage["free_human"],
            "warn_free_gb": self.warn_free_gb,
            "hard_stop_free_gb": self.hard_stop_free_gb,
            "usage": usage,
        }

    def assert_available(self, required_gb: float = 0.0, path: Optional[str] = None) -> dict[str, Any]:
        """Raise if space is below the hard-stop threshold or ``required_gb``."""

        report = self.check(path)
        if report["status"] == "hard_stop" or report["free_gb"] < required_gb:
            from src.utils.errors import DatasetAccessError

            raise DatasetAccessError(
                f"Insufficient disk space at {report['usage']['path']}: {report['free_human']} free "
                f"(need {required_gb:.2f} GB, hard-stop below {self.hard_stop_free_gb} GB).",
                hint="Free space or reduce cache/output sizes before proceeding.",
                context=report,
            )
        return report
