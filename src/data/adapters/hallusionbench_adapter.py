"""Adapter for HallusionBench (visual illusion, language hallucination, reasoning).

``HallusionBench.json`` is a JSON array whose entries carry ``category``,
``subcategory``, ``visual_input``/``set_id``/``figure_id``, ``question``,
``gt_answer``/``gt_answer_details`` and an optional ``filename``. The adapter
reports the *actual* number of evaluable items (those carrying a ``gt_answer``)
rather than a nominal dataset size.

This is an **external benchmark**: it must NEVER be used to train the main
models. It exists purely for evaluation.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.streaming_reader import StreamingReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["HallusionBenchAdapter"]


class HallusionBenchAdapter(DatasetAdapter):
    """Normalise HallusionBench questions into evaluable QA records."""

    name = "hallusionbench"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        super().__init__(root)
        self._streamer = StreamingReader()
        self._example_index: Optional[dict[str, Path]] = None

    # ---- Paths -------------------------------------------------------------
    def annotation_file(self) -> Optional[Path]:
        if self._root is None or not self._root.exists():
            return None
        for path in iter_paths(self._root, ["HallusionBench.json", "*HallusionBench*.json"]):
            if path.suffix.lower() == ".json":
                return path
        return None

    def example_files(self) -> list[Path]:
        if self._root is None or not self._root.exists():
            return []
        examples = self._root / "examples"
        base = examples if examples.is_dir() else self._root
        return [p for p in iter_paths(base, ["*.png", "*.jpg", "*.jpeg"])]

    def _example_index_map(self) -> dict[str, Path]:
        if self._example_index is None:
            self._example_index = {p.stem: p for p in self.example_files()}
        return self._example_index

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("HallusionBench root not found locally.")
            return result
        annotation = self.annotation_file()
        images = self.example_files()
        result.available = annotation is not None
        result.annotation_files = 1 if annotation else 0
        result.media_files = len(images)
        result.formats = sorted(count_by_extension(images))
        result.locally_discovered = 1 if annotation else 0
        result.validated = annotation is not None
        result.add_note("External benchmark: never used for main-model training.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        annotation = self.annotation_file()
        evaluable = 0
        total = 0
        by_category: dict[str, int] = {}
        if annotation is not None:
            try:
                for row in self._streamer.iter_json_array(annotation):
                    total += 1
                    category = str(row.get("category"))
                    by_category[category] = by_category.get(category, 0) + 1
                    if row.get("gt_answer") not in (None, ""):
                        evaluable += 1
            except Exception:  # noqa: BLE001 - audit is best-effort
                pass
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "annotation_file": str(annotation) if annotation else None,
            "total_questions": total,
            "evaluable_questions": evaluable,
            "by_category": by_category,
            "num_example_images": len(self.example_files()),
            "note": "Reports actual evaluable counts; external benchmark only.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "role": "external_benchmark",
            "tasks": [
                "visual_illusion",
                "language_hallucination",
                "visual_reasoning",
            ],
            "use_for_training": False,
            "reports_actual_evaluable_counts": True,
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        annotation = self.annotation_file()
        if annotation is None:
            return
        produced = 0
        try:
            for row in self._streamer.iter_json_array(annotation):
                yield self._qa_record(row)
                produced += 1
                if max_samples is not None and produced >= max_samples:
                    return
        except Exception:  # noqa: BLE001 - tolerate unreadable annotation file
            return

    def _qa_record(self, row: dict[str, Any]) -> NOCAPBenchRecord:
        figure_key = f"{row.get('set_id')}_{row.get('figure_id')}"
        filename = row.get("filename")
        reference = filename or figure_key
        resolved = self._example_index_map().get(Path(str(reference)).stem)
        gt_answer = row.get("gt_answer")
        return NOCAPBenchRecord(
            sample_id=f"hallusionbench:{row.get('category')}:{row.get('question_id')}",
            source_dataset=self.name,
            source_record_id=str(row.get("question_id")),
            source_split="test",
            media_type="image",
            media_reference=str(resolved) if resolved is not None else reference,
            media_access_mode="local",
            image_id=figure_key,
            question=row.get("question"),
            reference_answer=str(gt_answer) if gt_answer not in (None, "") else None,
            candidate_answer=None,
            claim_text=row.get("question"),
            claim_type=_claim_type(row),
            verdict=None,
            annotation_source="hallusionbench",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=False,
            is_human_validated=True,
            evidence_completeness=1.0 if resolved is not None else 0.0,
            split="test",
        )


def _claim_type(row: dict[str, Any]) -> str:
    category = str(row.get("category") or "").upper()
    subcategory = str(row.get("subcategory") or "").lower()
    if "chart" in subcategory or "figure" in subcategory:
        return "GENERAL_SEMANTIC"
    if category.startswith("VD"):
        return "SPATIAL"
    return "GENERAL_SEMANTIC"
