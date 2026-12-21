"""Dataset layer for the NO-CAP-Bench claim records.

Sub-package exports the per-model :class:`torch.utils.data.Dataset`
implementations (all built on :class:`BaseFeatureDataset`), the streaming and
resumable-sampling utilities and the collate functions.

``torch`` is imported lazily; the package imports cleanly without it and only
raises :class:`~src.utils.errors.DependencyError` when a dataset is instantiated.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from src.data.schema import NOCAPBenchRecord
from src.utils.errors import DependencyError

try:  # torch is an environment-managed dependency; import it lazily.
    import torch
    from torch.utils.data import Dataset as _TorchDataset
except Exception:  # pragma: no cover - torch optional at import time
    torch = None  # type: ignore[assignment]

    class _TorchDataset:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise DependencyError(
            "PyTorch is required for the dataset layer.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        )


#: Label index used for "ignore this sample" in cross-entropy losses.
IGNORE_INDEX = -100


class BaseFeatureDataset(_TorchDataset):
    """Shared plumbing: record filtering and feature lookup from a cache."""

    def __init__(
        self,
        records: Sequence[NOCAPBenchRecord],
        feature_source: Any,
        *,
        split: Optional[str] = None,
        max_samples: Optional[int] = None,
        require_features: bool = True,
    ) -> None:
        _require_torch()
        super().__init__()
        items = list(records)
        if split is not None:
            items = [r for r in items if getattr(r, "split", None) == split]
        self.feature_source = feature_source
        self.missing_sample_ids: List[str] = []
        if require_features and feature_source is not None and hasattr(feature_source, "has"):
            kept: List[NOCAPBenchRecord] = []
            for record in items:
                if feature_source.has(record.sample_id):
                    kept.append(record)
                else:
                    self.missing_sample_ids.append(record.sample_id)
            items = kept
        if max_samples is not None and max_samples >= 0:
            items = items[:max_samples]
        self.records: List[NOCAPBenchRecord] = items

    def __len__(self) -> int:
        return len(self.records)

    # ---- feature access ----------------------------------------------- #
    def feature_dict(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        if self.feature_source is None:
            return {}
        try:
            return self.feature_source.get_features(record.sample_id)
        except KeyError:
            return {}

    def _feature_tensors(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        tensors: Dict[str, Any] = {}
        for group, value in self.feature_dict(record).items():
            array = value
            if not torch.is_tensor(array):
                array = torch.as_tensor(array)
            tensors[group] = array.to(torch.float32)
        return tensors

    # ---- hooks -------------------------------------------------------- #
    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        """Return label tensors for ``record`` (overridden per dataset)."""

        return {}

    def __getitem__(self, index: int) -> Dict[str, Any]:
        record = self.records[index]
        item: Dict[str, Any] = {"sample_id": record.sample_id}
        item.update(self._feature_tensors(record))
        item.update(self._label_fields(record))
        return item

    def describe(self) -> Dict[str, Any]:
        return {
            "num_records": len(self.records),
            "num_missing_features": len(self.missing_sample_ids),
        }


# ---- submodule imports (kept last so ``BaseFeatureDataset`` is defined) - #
from src.ml.datasets.claim_dataset import ClaimVerificationDataset  # noqa: E402
from src.ml.datasets.collators import (  # noqa: E402
    collate_classification,
    collate_grounding,
    collate_items,
    collate_multilabel,
    collate_video,
    get_collator,
)
from src.ml.datasets.grounding_dataset import GroundingDataset  # noqa: E402
from src.ml.datasets.hallucination_dataset import HallucinationDataset  # noqa: E402
from src.ml.datasets.resumable_sampler import ResumableSampler  # noqa: E402
from src.ml.datasets.streaming_dataset import StreamingFeatureDataset  # noqa: E402
from src.ml.datasets.uncertainty_dataset import UncertaintyDataset  # noqa: E402
from src.ml.datasets.video_dataset import VideoDataset  # noqa: E402

__all__ = [
    "IGNORE_INDEX",
    "BaseFeatureDataset",
    "ClaimVerificationDataset",
    "HallucinationDataset",
    "UncertaintyDataset",
    "GroundingDataset",
    "VideoDataset",
    "StreamingFeatureDataset",
    "ResumableSampler",
    "collate_items",
    "collate_classification",
    "collate_multilabel",
    "collate_grounding",
    "collate_video",
    "get_collator",
]
