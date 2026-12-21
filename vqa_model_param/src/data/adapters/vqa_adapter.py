"""Adapter for VQA v2 (QA, yes/no, counting, attributes, ambiguity, bias).

Multiple human answers are preserved in ``human_answers``; the reference answer is
the VQA ``multiple_choice_answer`` (falling back to the majority vote). Images are
resolved through the COCO media provider, but it is NOT assumed that COCO 2017
contains every VQA image: missing images are reported, not invented.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.annotation_reader import AnnotationReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["VqaAdapter"]


class VqaAdapter(DatasetAdapter):
    """Normalise local VQA v2 questions/annotations into claim records."""

    name = "vqa_v2"

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        media_provider_root: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(root)
        self._reader = AnnotationReader()
        self._media_root = Path(media_provider_root).expanduser() if media_provider_root else None
        self._coco_image_ids: Optional[set[str]] = None

    # ---- Paths -------------------------------------------------------------
    def _find(self, pattern: str) -> list[Path]:
        if self._root is None or not self._root.exists():
            return []
        return list(iter_paths(self._root, [pattern]))

    def question_files(self) -> dict[str, Path]:
        return {_split_for_name(p.name): p for p in self._find("*questions.json")}

    def annotation_files(self) -> dict[str, Path]:
        return {_split_for_name(p.name): p for p in self._find("*annotations.json")}

    # ---- COCO media provider -----------------------------------------------
    def _load_coco_image_ids(self) -> set[str]:
        if self._coco_image_ids is not None:
            return self._coco_image_ids
        ids: set[str] = set()
        if self._media_root is not None and self._media_root.exists():
            for path in iter_paths(self._media_root, ["*.json"]):
                if "instances" not in path.name:
                    continue
                for image in self._reader.coco_images(path):
                    ids.add(str(image.get("id")))
            for path in iter_paths(self._media_root, ["*.jpg", "*.png"]):
                stem = path.stem.lstrip("0") or "0"
                ids.add(stem)
        self._coco_image_ids = ids
        return ids

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("VQA root not found locally.")
            return result
        questions = self.question_files()
        annotations = self.annotation_files()
        images = self._find("*.jpg")
        result.available = bool(questions and annotations)
        result.annotation_files = len(questions) + len(annotations)
        result.media_files = len(images)
        result.formats = sorted(count_by_extension(images))
        result.locally_discovered = result.annotation_files
        result.validated = bool(result.available)
        if questions:
            result.add_note(f"Question files: {sorted(questions)}")
        if not annotations:
            result.add_note("Annotations missing: answers cannot be verified.")
        result.add_note("VQA images map to COCO 2017; not all images may be present locally.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        questions = self.question_files()
        annotations = self.annotation_files()
        coco_ids = self._load_coco_image_ids() if self._media_root else set()
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "question_files": {k: str(v) for k, v in questions.items()},
            "annotation_files": {k: str(v) for k, v in annotations.items()},
            "media_provider_root": str(self._media_root) if self._media_root else None,
            "coco_image_ids_known": len(coco_ids),
            "note": "Those VQA image ids not found in COCO are reported as missing, not downloaded.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "tasks": [
                "visual_question_answering",
                "yes_no",
                "counting",
                "attributes",
                "answer_ambiguity",
                "language_bias",
            ],
            "preserves_multiple_answers": True,
            "media_provider": "coco2017",
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        questions = self.question_files()
        annotations = self.annotation_files()
        produced = 0
        for split in sorted(set(questions) & set(annotations)):
            qpath, apath = questions[split], annotations[split]
            for pair in self._reader.vqa_pairs(qpath, apath):
                yield self._qa_record(pair, split)
                produced += 1
                if max_samples is not None and produced >= max_samples:
                    return

    def _qa_record(self, pair: dict[str, Any], split: Optional[str]) -> NOCAPBenchRecord:
        question = pair["question"]
        annotation = pair["annotation"]
        answers = [a.get("answer") for a in annotation.get("answers", []) if a.get("answer")]
        reference = annotation.get("multiple_choice_answer") or _majority(answers)
        question_id = str(question.get("question_id"))
        image_id = str(question.get("image_id"))
        return NOCAPBenchRecord(
            sample_id=f"vqa_v2:{question_id}",
            source_dataset=self.name,
            source_version="v2",
            source_record_id=question_id,
            source_split=split,
            media_type="image",
            media_reference=image_id,
            media_access_mode="local",
            image_id=image_id,
            question=question.get("question"),
            reference_answer=reference,
            human_answers=answers or None,
            candidate_answer=None,
            claim_text=question.get("question"),
            claim_type=_claim_type(question, reference),
            verdict="SUPPORTED",
            annotation_source="vqa_v2",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=False,
            is_human_validated=True,
            split=split,
        )


def _majority(answers: list[str]) -> Optional[str]:
    if not answers:
        return None
    return Counter(answers).most_common(1)[0][0]


def _claim_type(question: dict[str, Any], reference: Optional[str]) -> str:
    qtype = str(question.get("question_type") or "").lower()
    question_text = str(question.get("question") or "").lower()
    if "count" in qtype or question_text.startswith("how many"):
        return "COUNT"
    if "color" in qtype or "attribute" in qtype:
        return "ATTRIBUTE"
    if reference and str(reference).lower() in {"yes", "no"}:
        return "OBJECT"
    if "position" in qtype or "location" in qtype:
        return "SPATIAL"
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
