"""Claim-verification dataset (Model 1).

Yields the visual/textual/evidence feature groups from a
:class:`~src.ml.features.feature_cache.FeatureCache` together with the 3-class
verdict label (``SUPPORTED`` / ``CONTRADICTED`` / ``INSUFFICIENT_EVIDENCE``).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from src.data.schema import NOCAPBenchRecord
from src.ml.datasets import IGNORE_INDEX, BaseFeatureDataset
from src.verification.taxonomy import VERDICT_TO_INDEX


class ClaimVerificationDataset(BaseFeatureDataset):
    """Torch dataset for multimodal claim verification."""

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

    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        from src.ml.datasets import torch

        verdict = record.verdict
        index = VERDICT_TO_INDEX.get(verdict, IGNORE_INDEX) if verdict else IGNORE_INDEX
        return {
            "label": torch.tensor(int(index), dtype=torch.long),
            "has_label": torch.tensor(index != IGNORE_INDEX, dtype=torch.bool),
        }


__all__ = ["ClaimVerificationDataset"]
