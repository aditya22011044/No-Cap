"""Adapter for GQA (spatial/compositional/logical reasoning, relationships).

GQA questions reuse local Visual Genome images. Reasoning programs and scene-graph
references cannot be stored in the fixed NO-CAP-Bench schema without polluting
unrelated fields, so they are preserved through the explicit
:meth:`GqaAdapter.normalize_with_extras` API (which yields ``(record, extras)``)
while :meth:`GqaAdapter.normalize` yields records only, mapping the primary
relation into the record's subject/predicate/object triplet.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.annotation_reader import AnnotationReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["GqaAdapter"]

_CLAIM_TYPE_BY_TYPE = {
    "count": "COUNT",
    "count1": "COUNT",
    "spatial": "SPATIAL",
    "position": "SPATIAL",
    "relate": "RELATIONSHIP",
    "relation": "RELATIONSHIP",
    "attribute": "ATTRIBUTE",
    "color": "ATTRIBUTE",
    "category": "OBJECT",
    "object": "OBJECT",
    "compare": "GENERAL_SEMANTIC",
    "logical": "GENERAL_SEMANTIC",
    "verify": "OBJECT",
    "exist": "OBJECT",
}


class GqaAdapter(DatasetAdapter):
    """Normalise local GQA questions into claim records."""

    name = "gqa"

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        media_provider_root: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(root)
        self._reader = AnnotationReader()
        self._media_root = Path(media_provider_root).expanduser() if media_provider_root else None

    # ---- Paths -------------------------------------------------------------
    def question_files(self) -> dict[str, Path]:
        if self._root is None or not self._root.exists():
            return {}
        return {p.stem: p for p in iter_paths(self._root, ["*questions.json"])}

    def media_root(self) -> Optional[Path]:
        return self._media_root

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("GQA root not found locally.")
            return result
        files = self.question_files()
        result.available = bool(files)
        result.annotation_files = len(files)
        result.locally_discovered = len(files)
        result.validated = bool(files)
        if files:
            result.add_note(f"Question files: {sorted(files)}")
        media = []
        if self._media_root and self._media_root.exists():
            media = list(iter_paths(self._media_root, ["*.jpg"]))
            result.media_files = len(media)
            result.formats = sorted(count_by_extension(media))
        else:
            result.add_note("Visual Genome media root not provided; image resolution deferred.")
        result.add_note("GQA images are a Visual Genome subset and are not re-downloaded.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        files = self.question_files()
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "question_files": {k: str(v) for k, v in files.items()},
            "media_root": str(self._media_root) if self._media_root else None,
            "note": "Reasoning programs and scene-graph refs preserved via normalize_with_extras().",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "tasks": [
                "spatial_reasoning",
                "compositional_reasoning",
                "relationship_verification",
                "attribute_verification",
                "false_premise",
            ],
            "preserves_reasoning_program": True,
            "media_provider": "visual_genome",
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        for record, _extras in self.normalize_with_extras(max_samples=max_samples):
            yield record

    def normalize_with_extras(
        self, max_samples: Optional[int] = None
    ) -> Iterator[tuple[NOCAPBenchRecord, dict[str, Any]]]:
        """Yield ``(record, extras)`` where extras carry program/scene-graph data."""

        produced = 0
        for stem, path in self.question_files().items():
            split = _split_for_name(stem)
            for question in self._reader.gqa_questions(path):
                yield self._build(question, stem, split)
                produced += 1
                if max_samples is not None and produced >= max_samples:
                    return

    def _build(
        self, question: dict[str, Any], stem: str, split: Optional[str]
    ) -> tuple[NOCAPBenchRecord, dict[str, Any]]:
        program = question.get("program")
        subject, predicate, obj = _primary_relation(program)
        types = question.get("types") or {}
        claim_type = _claim_type(types)
        image_id = str(question.get("imageId"))
        scene_graph_ref = {
            "image_id": image_id,
            "embedded_scene_graph": "sceneGraph" in question,
        }
        extras = {
            "reasoning_program": program,
            "semantic": question.get("semantic"),
            "scene_graph_ref": scene_graph_ref,
            "answer": question.get("answer"),
            "full_answer": question.get("fullAnswer"),
        }
        record = NOCAPBenchRecord(
            sample_id=f"gqa:{question.get('questionId')}",
            source_dataset=self.name,
            source_version=None,
            source_record_id=str(question.get("questionId")),
            source_split=split,
            media_type="image",
            media_reference=image_id,
            media_access_mode="local",
            image_id=image_id,
            question=question.get("question"),
            reference_answer=question.get("answer"),
            claim_text=question.get("question"),
            claim_type=claim_type,
            verdict="SUPPORTED",
            subject=subject,
            predicate=predicate,
            object=obj,
            annotation_source=f"gqa/{stem}",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=bool(question.get("isBalanced") is False),
            is_human_validated=False,
            split=split,
        )
        return record, extras


def _primary_relation(program: Optional[list[Any]]) -> tuple[Optional[str], Optional[str], Optional[str]]:
    if not program:
        return None, None, None
    for step in reversed(program):
        if isinstance(step, dict) and "relate" in step:
            relation = step["relate"]
            if isinstance(relation, (list, tuple)) and len(relation) == 3:
                return str(relation[0]), str(relation[1]), str(relation[2])
    return None, None, None


def _claim_type(types: dict[str, Any]) -> str:
    for key in types:
        mapped = _CLAIM_TYPE_BY_TYPE.get(str(key).lower())
        if mapped:
            return mapped
    return "GENERAL_SEMANTIC"


def _split_for_name(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("train"):
        return "train"
    if lowered.startswith("val"):
        return "validation"
    if lowered.startswith("test") or "challenge" in lowered:
        return "test"
    return "unknown"
