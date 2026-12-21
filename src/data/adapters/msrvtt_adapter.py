"""Adapter for MSR-VTT (video caption verification, action hallucination, alignment).

The annotation file ``annotation/MSR_VTT.json`` follows the COCO layout: an
``images`` array whose entries are videos (``{"id": "videoN"}``) and an
``annotations`` array of captions keyed by ``image_id``. Captions are streamed
incrementally.

Frame sampling is configurable, but the adapter never *invents* temporal
boundaries: ``frame_timestamps``/``temporal_segments`` stay ``None`` unless a
future step decodes the video and learns real timings. Sampling settings are
recorded purely as provenance so downstream video models read them consistently.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.annotation_reader import AnnotationReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["MSRVTTAdapter"]

_VIDEO_PATTERNS = ["*.mp4", "*.avi", "*.mkv", "*.webm", "*.mov"]


class MSRVTTAdapter(DatasetAdapter):
    """Normalise MSR-VTT captions into video caption verification records."""

    name = "msrvtt"

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        frames_per_video: Optional[int] = None,
    ) -> None:
        super().__init__(root)
        self._reader = AnnotationReader()
        self._frames_per_video = frames_per_video
        self._index: Optional[dict[str, Path]] = None

    # ---- Paths -------------------------------------------------------------
    def annotation_file(self) -> Optional[Path]:
        if self._root is None or not self._root.exists():
            return None
        for candidate in iter_paths(self._root, ["MSR_VTT.json", "*MSR*VTT*.json"]):
            if candidate.suffix.lower() == ".json":
                return candidate
        return None

    def video_files(self) -> list[Path]:
        if self._root is None or not self._root.exists():
            return []
        return [p for p in iter_paths(self._root, _VIDEO_PATTERNS) if not p.name.startswith("._")]

    def video_index(self) -> dict[str, Path]:
        """Map a ``videoN`` id to its local file path."""

        if self._index is None:
            self._index = {p.stem: p for p in self.video_files()}
        return self._index

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("MSR-VTT root not found locally.")
            return result
        annotation = self.annotation_file()
        videos = self.video_files()
        result.available = annotation is not None
        result.annotation_files = 1 if annotation else 0
        result.media_files = len(videos)
        result.formats = sorted(count_by_extension(videos))
        result.locally_discovered = len(videos)
        result.validated = bool(annotation and videos)
        if annotation is not None:
            result.add_note(f"Annotation file: {annotation.name}")
        if not videos:
            result.add_note("No video files found; captions cannot be verified against media.")
        result.add_note("Temporal boundaries are not invented; frame timestamps remain unset.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        annotation = self.annotation_file()
        videos = self.video_files()
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "annotation_file": str(annotation) if annotation else None,
            "num_videos": len(videos),
            "video_by_extension": count_by_extension(videos),
            "frames_per_video": self._frames_per_video,
            "note": "Frame sampling is configurable; timestamps are never fabricated.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "video",
            "tasks": [
                "video_caption_verification",
                "action_hallucination",
                "video_text_alignment",
            ],
            "configurable_frame_sampling": True,
            "invents_temporal_boundaries": False,
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        annotation = self.annotation_file()
        if annotation is None:
            return
        index = self.video_index()
        produced = 0
        for caption in self._reader.coco_captions(annotation):
            yield self._caption_record(caption, index)
            produced += 1
            if max_samples is not None and produced >= max_samples:
                return

    def _caption_record(self, caption: dict[str, Any], index: dict[str, Path]) -> NOCAPBenchRecord:
        video_id = str(caption.get("image_id"))
        path = index.get(video_id)
        reference = str(path) if path is not None else video_id
        return NOCAPBenchRecord(
            sample_id=f"msrvtt:caption:{caption.get('id')}",
            source_dataset=self.name,
            source_version="1.0",
            source_record_id=str(caption.get("id")),
            media_type="video",
            media_reference=reference,
            media_access_mode="local",
            video_id=video_id,
            claim_text=caption.get("caption"),
            claim_type="GENERAL_SEMANTIC",
            verdict="SUPPORTED",
            annotation_source="msrvtt/annotation/MSR_VTT.json",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=False,
            is_human_validated=False,
            evidence_completeness=1.0 if path is not None else 0.0,
            split="train",
        )
