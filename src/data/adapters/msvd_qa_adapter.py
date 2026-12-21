"""Adapter for MSVD-QA (video QA, action verification, answer consistency).

Each ``*_qa.json`` file is a top-level JSON array of
``{"answer", "id", "question", "video_id"}`` records. Videos live under
``video/vid<N>.avi``. The adapter verifies that each referenced video file
actually exists and reports the limitation when videos are missing rather than
assuming availability.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.streaming_reader import StreamingReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["MSVDQAAdapter"]

_QA_PATTERNS = ["*_qa.json", "*qa*.json"]


class MSVDQAAdapter(DatasetAdapter):
    """Normalise MSVD-QA questions into video QA records."""

    name = "msvd_qa"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        super().__init__(root)
        self._streamer = StreamingReader()

    # ---- Paths -------------------------------------------------------------
    def qa_files(self) -> dict[str, Path]:
        if self._root is None or not self._root.exists():
            return {}
        found: dict[str, Path] = {}
        for path in iter_paths(self._root, _QA_PATTERNS):
            found[_split_for_name(path.name)] = path
        return found

    def video_dir(self) -> Optional[Path]:
        if self._root is None:
            return None
        candidate = self._root / "video"
        return candidate if candidate.is_dir() else None

    def video_path(self, video_id: Any) -> Optional[Path]:
        directory = self.video_dir()
        if directory is None:
            return None
        path = directory / f"vid{video_id}.avi"
        return path if path.exists() else None

    def video_files(self) -> list[Path]:
        directory = self.video_dir()
        if directory is None:
            return []
        return list(iter_paths(directory, ["vid*.avi", "vid*.mp4"]))

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("MSVD-QA root not found locally.")
            return result
        files = self.qa_files()
        videos = self.video_files()
        result.available = bool(files)
        result.annotation_files = len(files)
        result.media_files = len(videos)
        result.formats = sorted(count_by_extension(videos))
        result.locally_discovered = len(files)
        result.validated = bool(files and videos)
        if files:
            result.add_note(f"QA files: {sorted(files)}")
        if not videos:
            result.add_note("No videos under 'video/'; QA records cannot be fully verified.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        files = self.qa_files()
        videos = self.video_files()
        known_ids = {p.stem.replace("vid", "") for p in videos}
        missing_reported: dict[str, int] = {}
        total = 0
        inspected = 0
        for _split, path in files.items():
            missing = 0
            try:
                for row in self._streamer.iter_json_array(path):
                    total += 1
                    inspected += 1
                    if str(row.get("video_id")) not in known_ids:
                        missing += 1
            except Exception:  # noqa: BLE001 - audit is best-effort
                pass
            missing_reported[_split] = missing
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "qa_files": {k: str(v) for k, v in files.items()},
            "num_videos": len(videos),
            "records_inspected": inspected,
            "missing_videos_by_split": missing_reported,
            "note": "Missing videos are reported as a limitation, never downloaded.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "video",
            "tasks": [
                "video_question_answering",
                "action_verification",
                "answer_consistency",
            ],
            "verifies_video_existence": True,
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        produced = 0
        for split, path in sorted(self.qa_files().items()):
            try:
                for row in self._streamer.iter_json_array(path):
                    yield self._qa_record(row, split)
                    produced += 1
                    if max_samples is not None and produced >= max_samples:
                        return
            except Exception:  # noqa: BLE001 - tolerate unreadable split files
                continue

    def _qa_record(self, row: dict[str, Any], split: Optional[str]) -> NOCAPBenchRecord:
        video_id = str(row.get("video_id"))
        video_path = self.video_path(video_id)
        reference = str(video_path) if video_path is not None else f"vid{video_id}.avi"
        return NOCAPBenchRecord(
            sample_id=f"msvd_qa:{row.get('id')}",
            source_dataset=self.name,
            source_record_id=str(row.get("id")),
            source_split=split,
            media_type="video",
            media_reference=reference,
            media_access_mode="local",
            video_id=video_id,
            question=row.get("question"),
            reference_answer=row.get("answer"),
            claim_text=row.get("question"),
            claim_type=_claim_type(row.get("question")),
            verdict="SUPPORTED",
            annotation_source="msvd_qa",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=False,
            is_human_validated=False,
            evidence_completeness=1.0 if video_path is not None else 0.0,
            split=split,
        )


def _claim_type(question: Any) -> str:
    text = str(question or "").lower()
    if text.startswith("how many") or "how many" in text:
        return "COUNT"
    if text.startswith("where") or "where" in text:
        return "SPATIAL"
    if text.startswith("why") or "why" in text:
        return "ACTION"
    return "GENERAL_SEMANTIC"


def _split_for_name(file_name: str) -> str:
    lowered = file_name.lower()
    if "train" in lowered:
        return "train"
    if "val" in lowered:
        return "validation"
    if "test" in lowered:
        return "test"
    return "unknown"
