"""Grounding & segmentation reliability dataset (Model 4).

Consumes detection/clip/segmentation/quality features and predicts one of
:data:`~src.verification.taxonomy.GROUNDING_LABELS`. Ground-truth boxes and masks
are included ONLY for supervision/evaluation; they must never be fed to the
model as runtime inputs (see ``configs/training/grounding_verifier.yaml``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.data.schema import NOCAPBenchRecord
from src.ml.datasets import IGNORE_INDEX, BaseFeatureDataset
from src.verification.taxonomy import (
    GROUNDING_DISTRACTOR,
    GROUNDING_INCORRECT,
    GROUNDING_INSUFFICIENT,
    GROUNDING_TO_INDEX,
    GROUNDING_VALID,
    VERDICT_INSUFFICIENT,
)


def derive_grounding_label(record: NOCAPBenchRecord) -> Optional[str]:
    """Derive a grounding-reliability label from a NO-CAP-Bench record."""

    hallucinations = set(record.hallucination_type or [])
    if "DISTRACTOR_CONFUSION" in hallucinations:
        return GROUNDING_DISTRACTOR
    if {"FALSE_POSITIVE_GROUNDING", "GROUNDING_HALLUCINATION", "OBJECT_SUBSTITUTION_ERROR"} & hallucinations:
        return GROUNDING_INCORRECT
    if record.verdict == VERDICT_INSUFFICIENT:
        return GROUNDING_INSUFFICIENT
    if not (record.bounding_boxes or record.mask_references):
        return GROUNDING_INSUFFICIENT
    if record.bounding_boxes:
        return GROUNDING_VALID
    return None


class GroundingDataset(BaseFeatureDataset):
    """Torch dataset for grounding reliability classification."""

    def __init__(
        self,
        records: Sequence[NOCAPBenchRecord],
        feature_source: Any,
        *,
        split: Optional[str] = None,
        max_samples: Optional[int] = None,
        require_features: bool = True,
    ) -> None:
        super().__init__(
            records,
            feature_source,
            split=split,
            max_samples=max_samples,
            require_features=require_features,
        )

    @staticmethod
    def _boxes_to_tensor(record: NOCAPBenchRecord) -> "Any":
        from src.ml.datasets import torch

        boxes: List[List[float]] = []
        for box in record.bounding_boxes or []:
            if isinstance(box, dict):
                coords = box.get("bbox") or box.get("box") or box.get("xyxy")
            else:
                coords = box
            if coords and len(coords) >= 4:
                boxes.append([float(v) for v in coords[:4]])
        if not boxes:
            return torch.zeros((0, 4), dtype=torch.float32)
        return torch.tensor(boxes, dtype=torch.float32)

    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        from src.ml.datasets import torch

        label = derive_grounding_label(record)
        index = GROUNDING_TO_INDEX.get(label, IGNORE_INDEX) if label else IGNORE_INDEX
        return {
            "label": torch.tensor(int(index), dtype=torch.long),
            "has_label": torch.tensor(index != IGNORE_INDEX, dtype=torch.bool),
            "gt_boxes": self._boxes_to_tensor(record),
        }


__all__ = ["GroundingDataset", "derive_grounding_label"]
