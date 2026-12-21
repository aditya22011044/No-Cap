"""A size-bounded, LRU scratch cache for remote shards.

The cache is **disabled by default**: every mutating operation raises unless it is
constructed with ``enabled=True``. This prevents a remote loader from silently
persisting data. When enabled it enforces a maximum cache size in gigabytes,
validates free disk space before writing, removes stale/incomplete temp files and
records how many bytes were actually transferred and cached.
"""

from __future__ import annotations

import os
import shutil
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from src.utils.errors import ConfigurationError, DatasetAccessError
from src.utils.io import human_bytes

__all__ = ["BoundedCache"]


@dataclass
class _CacheEntry:
    key: str
    path: str
    size: int
    hits: int = 0


@dataclass
class BoundedCache:
    """LRU-evicting scratch cache with an explicit on/off switch."""

    scratch_dir: str
    max_cache_gb: float = 2.0
    enabled: bool = False
    min_free_gb: float = 1.0
    _entries: "OrderedDict[str, _CacheEntry]" = field(default_factory=OrderedDict)
    _bytes_transferred: int = 0
    _bytes_cached: int = 0
    _hits: int = 0
    _misses: int = 0
    _evictions: int = 0

    def __post_init__(self) -> None:
        if self.scratch_dir:
            os.makedirs(self.scratch_dir, exist_ok=True)

    # ---- Guards ------------------------------------------------------------
    def _require_enabled(self) -> None:
        if not self.enabled:
            raise ConfigurationError(
                "BoundedCache is disabled.",
                hint="Construct it with enabled=True (or set remote_cache.enabled) before caching.",
                context={"scratch_dir": self.scratch_dir},
            )

    @property
    def max_bytes(self) -> int:
        return int(self.max_cache_gb * (1024**3))

    @property
    def current_bytes(self) -> int:
        return sum(entry.size for entry in self._entries.values())

    # ---- Space checks ------------------------------------------------------
    def free_bytes(self) -> int:
        """Return free space on the scratch filesystem."""

        self._require_enabled()
        usage = shutil.disk_usage(self.scratch_dir)
        return int(usage.free)

    def _check_space(self, incoming_bytes: int) -> None:
        free = self.free_bytes()
        required = max(self.min_free_gb * (1024**3), incoming_bytes)
        if free - incoming_bytes < self.min_free_gb * (1024**3):
            self._evict_until(incoming_bytes + int(self.min_free_gb * (1024**3)) - free)
            free = self.free_bytes()
        if free - incoming_bytes < self.min_free_gb * (1024**3):
            raise DatasetAccessError(
                f"Insufficient free space in scratch dir ({human_bytes(free)} free, "
                f"need {human_bytes(required)}).",
                hint="Lower max_cache_gb, free space, or use genuine streaming.",
                context={"scratch_dir": self.scratch_dir, "incoming_bytes": incoming_bytes},
            )

    # ---- Temp-file hygiene -------------------------------------------------
    def cleanup_incomplete(self) -> list[str]:
        """Remove leftover ``*.tmp``/``*.part`` files from interrupted writes."""

        self._require_enabled()
        removed: list[str] = []
        if not os.path.isdir(self.scratch_dir):
            return removed
        for root, _dirs, files in os.walk(self.scratch_dir):
            for name in files:
                if name.endswith((".tmp", ".part", ".download")):
                    path = os.path.join(root, name)
                    try:
                        os.unlink(path)
                        removed.append(path)
                    except OSError:
                        continue
        return removed

    # ---- Core operations ---------------------------------------------------
    def put(self, key: str, data: bytes) -> str:
        """Cache ``data`` under ``key`` and return the file path."""

        self._require_enabled()
        incoming = len(data)
        self._check_space(incoming)
        path = os.path.join(self.scratch_dir, _safe_name(key))
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
        self._entries[key] = _CacheEntry(key=key, path=path, size=incoming)
        self._entries.move_to_end(key)
        self._bytes_transferred += incoming
        self._bytes_cached += incoming
        self._evict()
        return path

    def get(self, key: str) -> Optional[bytes]:
        """Return cached bytes for ``key`` (LRU touch) or ``None``."""

        self._require_enabled()
        entry = self._entries.get(key)
        if entry is None or not os.path.exists(entry.path):
            self._misses += 1
            return None
        with open(entry.path, "rb") as fh:
            data = fh.read()
        entry.hits += 1
        self._hits += 1
        self._entries.move_to_end(key)
        return data

    def get_path(self, key: str) -> Optional[str]:
        """Return the cached file path for ``key`` (LRU touch) or ``None``."""

        self._require_enabled()
        entry = self._entries.get(key)
        if entry is None or not os.path.exists(entry.path):
            self._misses += 1
            return None
        entry.hits += 1
        self._entries.move_to_end(key)
        return entry.path

    def contains(self, key: str) -> bool:
        self._require_enabled()
        entry = self._entries.get(key)
        return entry is not None and os.path.exists(entry.path)

    # ---- Eviction ----------------------------------------------------------
    def _evict(self) -> None:
        while self.current_bytes > self.max_bytes and self._entries:
            key = next(iter(self._entries))
            self._remove(key)
            self._evictions += 1

    def _evict_until(self, target_bytes: int) -> None:
        freed = 0
        while freed < target_bytes and self._entries:
            key = next(iter(self._entries))
            size = self._entries[key].size
            self._remove(key)
            freed += size
            self._evictions += 1

    def _remove(self, key: str) -> None:
        entry = self._entries.pop(key, None)
        if entry is None:
            return
        try:
            os.unlink(entry.path)
        except OSError:
            pass
        self._bytes_cached = max(0, self._bytes_cached - entry.size)

    def clear(self) -> None:
        """Remove every cached entry."""

        self._require_enabled()
        for key in list(self._entries):
            self._remove(key)

    # ---- Reporting ---------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Return cache utilisation and transfer counters."""

        return {
            "enabled": self.enabled,
            "scratch_dir": self.scratch_dir,
            "max_cache_gb": self.max_cache_gb,
            "current_bytes": self.current_bytes,
            "current_human": human_bytes(self.current_bytes),
            "bytes_transferred": self._bytes_transferred,
            "bytes_cached": self._bytes_cached,
            "entries": len(self._entries),
            "hits": self._hits,
            "misses": self._misses,
            "evictions": self._evictions,
        }


def _safe_name(key: str) -> str:
    """Translate an arbitrary cache key into a safe single-segment file name."""

    cleaned = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in key)
    return cleaned[:180] or "entry"
