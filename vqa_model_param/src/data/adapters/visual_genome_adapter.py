"""Adapter for Visual Genome (objects, attributes, relationships, regions).

The local copy may only contain images; scene-graph/region JSON may be absent.
When annotations are missing the adapter is deliberately conservative: it reports
the limitation and emits no object/relationship claims rather than inventing them.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.annotation_reader import AnnotationReader
from src.data.schema import NOCAPBenchRecord
from src.utils.validation import is_image_file

__all__ = ["VisualGenomeAdapter"]

_SCENE_GRAPH_PATTERNS = ["*scene_graph*.json", "*sceneGraph*.json", "*objects*.json"]
_REGION_PATTERNS = ["*region*description*.json", "*region_descriptions*.json"]


class VisualGenomeAdapter(DatasetAdapter):
    """Normalise Visual Genome scene graphs / region descriptions."""

    name = "visual_genome"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        super().__init__(root)
        self._reader = AnnotationReader()
        self._index: Optional[dict[str, Path]] = None

    # ---- Paths -------------------------------------------------------------
    def image_files(self) -> list[Path]:
        if self._root is None or not self._root.exists():
            return []
        return [p for p in iter_paths(self._root, ["*.jpg", "*.jpeg", "*.png"]) if is_image_file(str(p))]

    def image_index(self) -> dict[str, Path]:
        """Map ``image_id`` (file stem) to its local path."""

        if self._index is None:
            self._index = {p.stem: p for p in self.image_files()}
        return self._index

    def scene_graph_files(self) -> list[Path]:
        if self._root is None:
            return []
        found = list(iter_paths(self._root, _SCENE_GRAPH_PATTERNS))
        return [p for p in found if p.suffix.lower() == ".json"]

    def region_files(self) -> list[Path]:
        if self._root is None:
            return []
        found = list(iter_paths(self._root, _REGION_PATTERNS))
        return [p for p in found if p.suffix.lower() == ".json"]

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("Visual Genome root not found locally.")
            return result
        images = self.image_files()
        sg = self.scene_graph_files()
        regions = self.region_files()
        result.available = bool(images)
        result.media_files = len(images)
        result.annotation_files = len(sg) + len(regions)
        result.formats = sorted(count_by_extension(images))
        result.locally_discovered = len(images)
        result.validated = bool(images)
        if not sg:
            result.add_note("No scene-graph JSON found; object/relationship claims unavailable.")
        if not regions:
            result.add_note("No region-description JSON found.")
        result.add_note("Incomplete scene graphs are handled conservatively (no invented relations).")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "num_images": len(self.image_files()),
            "scene_graph_files": [str(p) for p in self.scene_graph_files()],
            "region_files": [str(p) for p in self.region_files()],
            "note": "Missing annotations are reported, never fabricated.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "tasks": [
                "objects",
                "attributes",
                "relationships",
                "scene_graphs",
                "region_descriptions",
            ],
            "is_media_provider_for": ["gqa"],
            "conservative_on_incomplete": True,
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        produced = 0
        index = self.image_index()
        for path in self.scene_graph_files():
            for graph in self._reader_node(path):
                record = self._object_record(graph, index)
                if record is not None:
                    yield record
                    produced += 1
                    if max_samples is not None and produced >= max_samples:
                        return
        for path in self.region_files():
            for region in self._reader_node(path):
                record = self._region_record(region, index)
                if record is not None:
                    yield record
                    produced += 1
                    if max_samples is not None and produced >= max_samples:
                        return

    def _reader_node(self, path: Path) -> Iterator[dict[str, Any]]:
        try:
            yield from self._reader._streamer.iter_records(str(path))
        except Exception:  # noqa: BLE001 - tolerate heterogeneous/partial files
            return

    def _resolve_reference(self, image_id: Any, index: dict[str, Path]) -> tuple[Optional[str], int]:
        key = str(image_id)
        path = index.get(key)
        if path is None:
            return key, 1
        return str(path), 0

    def _object_record(
        self, graph: dict[str, Any], index: dict[str, Path]
    ) -> Optional[NOCAPBenchRecord]:
        image_id = graph.get("image_id")
        if image_id is None:
            return None
        reference, missing = self._resolve_reference(image_id, index)
        objects = graph.get("objects") or []
        relations = [rel for obj in objects for rel in (obj.get("relations") or [])]
        return NOCAPBenchRecord(
            sample_id=f"visual_genome:sg:{image_id}",
            source_dataset=self.name,
            source_record_id=str(image_id),
            media_type="image",
            media_reference=reference,
            media_access_mode="local",
            image_id=str(image_id),
            claim_text=None,
            claim_type="OBJECT",
            verdict=None,
            subject=relations[0].get("subject", {}).get("name") if relations else None,
            predicate=relations[0].get("predicate") if relations else None,
            object=relations[0].get("object", {}).get("name") if relations else None,
            annotation_source="visual_genome/scene_graph",
            annotation_quality="gold",
            validation_status="AUTO",
            evidence_completeness=0.0 if missing else 1.0,
            split="train",
        )

    def _region_record(
        self, node: dict[str, Any], index: dict[str, Path]
    ) -> Optional[NOCAPBenchRecord]:
        image_id = node.get("image_id")
        if image_id is None:
            return None
        regions = node.get("regions") or []
        phrase = regions[0].get("phrase") if regions else None
        reference, missing = self._resolve_reference(image_id, index)
        boxes = [
            {"x": r.get("x"), "y": r.get("y"), "w": r.get("width"), "h": r.get("height")}
            for r in regions[:10]
        ]
        return NOCAPBenchRecord(
            sample_id=f"visual_genome:region:{image_id}",
            source_dataset=self.name,
            source_record_id=str(image_id),
            media_type="image",
            media_reference=reference,
            media_access_mode="local",
            image_id=str(image_id),
            claim_text=phrase,
            claim_type="GENERAL_SEMANTIC",
            verdict="SUPPORTED" if phrase else None,
            bounding_boxes=boxes or None,
            annotation_source="visual_genome/region_descriptions",
            annotation_quality="gold",
            validation_status="AUTO",
            evidence_completeness=0.0 if missing else 1.0,
            split="train",
        )
