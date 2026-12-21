"""Adapter for HalluSegBench (object substitution, distractor rejection).

Only the ``hallu_data/`` annotation files are consumed:

* ``gpt_object_swap_instructions.json`` - object-substitution pairs produced by a
  generative edit (``original_label`` -> ``new_label``).
* ``filtered_mask_metadata.json`` - ``{image_file, mask_file, label, ann_id}``.

These edits are **NOT ground truth**: they are synthetic, weakly-supervised
candidates. Records therefore carry ``validation_status="PENDING"`` and no
``verdict``. The adapter is capped at a small ``max_samples`` because the set is
an external benchmark, not a training corpus.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.streaming_reader import StreamingReader
from src.data.schema import NOCAPBenchRecord

__all__ = ["HalluSegBenchAdapter"]

#: External benchmark: keep the generated set intentionally small.
DEFAULT_MAX_SAMPLES = 500


class HalluSegBenchAdapter(DatasetAdapter):
    """Normalise HalluSegBench object-swap instructions (weakly supervised)."""

    name = "hallusegbench"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        super().__init__(root)
        self._streamer = StreamingReader()

    # ---- Paths -------------------------------------------------------------
    def instructions_file(self) -> Optional[Path]:
        return self._find_first(["gpt_object_swap_instructions.json", "*object_swap*.json"])

    def mask_metadata_file(self) -> Optional[Path]:
        return self._find_first(["filtered_mask_metadata.json", "*mask_metadata*.json"])

    def _find_first(self, patterns: list[str]) -> Optional[Path]:
        if self._root is None or not self._root.exists():
            return None
        for path in iter_paths(self._root, patterns):
            if path.suffix.lower() == ".json":
                return path
        return None

    def image_files(self) -> list[Path]:
        if self._root is None or not self._root.exists():
            return []
        return [p for p in iter_paths(self._root, ["*.jpg", "*.jpeg", "*.png"])]

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("HalluSegBench root (hallu_data/) not found locally.")
            return result
        instructions = self.instructions_file()
        metadata = self.mask_metadata_file()
        images = self.image_files()
        result.available = instructions is not None or metadata is not None
        result.annotation_files = sum(p is not None for p in (instructions, metadata))
        result.media_files = len(images)
        result.formats = sorted(count_by_extension(images))
        result.locally_discovered = result.annotation_files
        result.validated = instructions is not None
        if instructions is not None:
            result.add_note(f"Object-swap instructions: {instructions.name}")
        if metadata is not None:
            result.add_note(f"Mask metadata: {metadata.name}")
        result.add_note("Synthetic edits are NOT ground truth; use as external benchmark only.")
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "instructions_file": str(self.instructions_file()) if self.instructions_file() else None,
            "mask_metadata_file": str(self.mask_metadata_file()) if self.mask_metadata_file() else None,
            "num_images": len(self.image_files()),
            "default_max_samples": DEFAULT_MAX_SAMPLES,
            "ground_truth": False,
            "note": "Weakly-supervised synthetic pairs; never used as ground truth.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "role": "external_benchmark",
            "tasks": [
                "counterfactual_pairs",
                "object_substitution",
                "distractor_rejection",
                "segmentation_hallucination",
            ],
            "is_ground_truth": False,
            "is_synthetic": True,
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        cap = DEFAULT_MAX_SAMPLES if max_samples is None else min(max_samples, DEFAULT_MAX_SAMPLES)
        path = self.instructions_file()
        if path is None:
            return
        metadata = self._mask_index()
        produced = 0
        for pair in self._stream_list(path):
            record = self._swap_record(pair, metadata)
            yield record
            produced += 1
            if produced >= cap:
                return

    def _mask_index(self) -> dict[str, dict[str, Any]]:
        path = self.mask_metadata_file()
        if path is None:
            return {}
        index: dict[str, dict[str, Any]] = {}
        for entry in self._stream_list(path):
            key = str(entry.get("ann_id"))
            index[key] = entry
        return index

    def _stream_list(self, path: Path) -> Iterator[dict[str, Any]]:
        try:
            for row in self._streamer.iter_json_array(path):
                if isinstance(row, dict):
                    yield row
        except Exception:  # noqa: BLE001 - tolerate malformed benchmark files
            return

    def _swap_record(
        self, pair: dict[str, Any], metadata: dict[str, dict[str, Any]]
    ) -> NOCAPBenchRecord:
        ann_id = str(pair.get("ann_id"))
        image_file = pair.get("image_file")
        original = pair.get("original_label") or pair.get("label")
        replacement = pair.get("new_label")
        mask_entry = metadata.get(ann_id, {})
        sample_id = f"hallusegbench:{ann_id or image_file}"
        claim = None
        if replacement:
            claim = f"The image shows {replacement}."
        return NOCAPBenchRecord(
            sample_id=sample_id,
            source_dataset=self.name,
            source_record_id=ann_id or None,
            media_type="image",
            media_reference=image_file,
            media_access_mode="local",
            image_id=_image_stem(image_file),
            claim_text=claim,
            claim_type="OBJECT",
            verdict=None,
            hallucination_type=["OBJECT_SUBSTITUTION_ERROR"],
            target_object=replacement,
            subject=original,
            mask_references=[pair["mask_file"]] if pair.get("mask_file") else None,
            annotation_source="hallusegbench/gpt_object_swap_instructions",
            annotation_quality="synthetic",
            validation_status="PENDING",
            is_synthetic=True,
            is_human_validated=False,
            evidence_completeness=1.0 if mask_entry else 0.5,
            split="test",
        )


def _image_stem(image_file: Any) -> Optional[str]:
    if not image_file:
        return None
    return Path(str(image_file)).stem
