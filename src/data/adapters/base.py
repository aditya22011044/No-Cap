"""Base contract and shared helpers for dataset adapters."""

from __future__ import annotations

import abc
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from src.data.schema import NOCAPBenchRecord
from src.utils.logging_utils import get_logger
from src.utils.validation import is_image_file, is_video_file

__all__ = [
    "DiscoveryResult",
    "DatasetAdapter",
    "iter_paths",
    "count_by_extension",
    "resolve_local_root",
]

_LOGGER = get_logger(__name__)


@dataclass
class DiscoveryResult:
    """Outcome of probing a dataset on disk (and/or in the remote catalog)."""

    dataset: str
    available: bool
    root: Optional[Path] = None
    media_files: int = 0
    annotation_files: int = 0
    formats: list[str] = field(default_factory=list)
    missing_media: int = 0
    corrupted: int = 0
    notes: list[str] = field(default_factory=list)
    validated: bool = False
    # Count provenance (kept distinct; never conflated into one number).
    catalog_reported: Optional[int] = None
    locally_discovered: Optional[int] = None
    validated_count: Optional[int] = None
    sampled_validated: Optional[int] = None
    unknown_count: Optional[int] = None

    def add_note(self, note: str) -> None:
        """Append a note, ignoring exact duplicates."""

        if note and note not in self.notes:
            self.notes.append(note)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "available": self.available,
            "root": str(self.root) if self.root else None,
            "media_files": self.media_files,
            "annotation_files": self.annotation_files,
            "formats": list(self.formats),
            "missing_media": self.missing_media,
            "corrupted": self.corrupted,
            "notes": list(self.notes),
            "validated": self.validated,
            "catalog_reported": self.catalog_reported,
            "locally_discovered": self.locally_discovered,
            "validated_count": self.validated_count,
            "sampled_validated": self.sampled_validated,
            "unknown_count": self.unknown_count,
        }


class DatasetAdapter(abc.ABC):
    """Abstract adapter translating a raw dataset into NO-CAP-Bench records."""

    #: Logical dataset name, matching the key in ``configs/datasets.yaml``.
    name: str = "dataset"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self._root = Path(root).expanduser().resolve() if root is not None else None

    @property
    def root(self) -> Optional[Path]:
        return self._root

    @abc.abstractmethod
    def discover(self) -> DiscoveryResult:
        """Probe the dataset and report what is actually available."""

    @abc.abstractmethod
    def audit(self) -> dict[str, Any]:
        """Return a JSON-serialisable audit of the dataset contents."""

    @abc.abstractmethod
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        """Yield normalised :class:`NOCAPBenchRecord` objects."""

    @abc.abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return a structured description of what this adapter can produce."""

    def safe_normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        """Normalise while swallowing per-source errors into a logged warning."""

        try:
            yield from self.normalize(max_samples=max_samples)
        except Exception as exc:  # noqa: BLE001 - adapters must not crash the pipeline
            _LOGGER.warning("Adapter '%s' normalize failed: %s", self.name, exc)
            return


def iter_paths(root: str | os.PathLike[str], patterns: Iterable[str]) -> Iterator[Path]:
    """Yield files under ``root`` matching any of ``patterns`` (recursively).

    Patterns are glob expressions evaluated relative to ``root``; a bare pattern
    like ``"*.jpg"`` is applied recursively.
    """

    base = Path(root)
    if not base.exists():
        return
    seen: set[Path] = set()
    for pattern in patterns:
        effective = pattern if ("/" in pattern or pattern.startswith("**")) else f"**/{pattern}"
        for path in base.glob(effective):
            if path.is_file() and path not in seen:
                seen.add(path)
                yield path


def count_by_extension(paths: Iterable[str | Path]) -> dict[str, int]:
    """Count files by lower-cased extension (e.g. ``{".jpg": 100}``)."""

    counts: dict[str, int] = {}
    for item in paths:
        suffix = Path(item).suffix.lower() or "<none>"
        counts[suffix] = counts.get(suffix, 0) + 1
    return counts


def is_media_file(path: str | Path) -> bool:
    """Return ``True`` if ``path`` looks like an image or video file."""

    name = str(path)
    return is_image_file(name) or is_video_file(name)


def resolve_local_root(
    data_root: str | os.PathLike[str],
    *,
    default: str,
    hints: Optional[Iterable[str]] = None,
) -> Optional[Path]:
    """Locate a dataset folder under ``data_root`` by default name or hints."""

    base = Path(data_root)
    if not base.exists():
        return None
    default_path = base / default
    if default_path.exists():
        return default_path
    for hint in hints or []:
        candidate = base / hint
        if candidate.exists():
            return candidate
    # Case-insensitive fallback.
    lowered = {p.name.lower(): p for p in base.iterdir() if p.is_dir()}
    for name in [default, *(hints or [])]:
        match = lowered.get(str(name).lower())
        if match is not None:
            return match
    return None
