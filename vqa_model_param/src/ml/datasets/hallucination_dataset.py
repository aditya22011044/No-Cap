"""Hallucination-type dataset (Model 2, multi-label).

Produces a multi-hot target over the configured hallucination categories and a
per-element ``label_mask`` that marks which categories are annotated. Missing or
partially annotated categories are masked out so they never contribute gradient.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.data.schema import NOCAPBenchRecord
from src.ml.datasets import BaseFeatureDataset
from src.verification.taxonomy import HALLUCINATION_CATEGORIES


class HallucinationDataset(BaseFeatureDataset):
    """Multi-label dataset for hallucination-category classification."""

    def __init__(
        self,
        records: Sequence[NOCAPBenchRecord],
        feature_source: Any,
        *,
        categories: Optional[Sequence[str]] = None,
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
        self.categories: List[str] = list(categories or HALLUCINATION_CATEGORIES)

    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        from src.ml.datasets import torch

        active = set(record.hallucination_type or [])
        annotated = record.hallucination_type is not None
        target = [1.0 if cat in active else 0.0 for cat in self.categories]
        mask = [1.0 if annotated else 0.0 for _ in self.categories]
        return {
            "target": torch.tensor(target, dtype=torch.float32),
            "label_mask": torch.tensor(mask, dtype=torch.float32),
        }


__all__ = ["HallucinationDataset"]
