"""Video claim-verification dataset (Model 5).

Produces a variable-length ``video_frame_features`` tensor ``[T, D]`` with its
timestamps and an ``attention_mask`` ``[T]`` marking valid frames. Sequences come
from a sequence source (a mapping of ``sample_id -> ``frames``/``timestamps``, or
any object exposing ``get_sequence``); frames are sub-sampled to the configured
budget and short clips are zero-padded and masked.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.data.schema import NOCAPBenchRecord
from src.ml.datasets import IGNORE_INDEX, BaseFeatureDataset
from src.verification.taxonomy import VERDICT_TO_INDEX


class VideoDataset(BaseFeatureDataset):
    """Torch dataset for temporal video claim verification."""

    def __init__(
        self,
        records: Sequence[NOCAPBenchRecord],
        feature_source: Any,
        *,
        sequence_source: Any = None,
        split: Optional[str] = None,
        max_samples: Optional[int] = None,
        require_features: bool = False,
        minimum_frames: int = 8,
        maximum_frames: int = 32,
    ) -> None:
        super().__init__(
            records,
            feature_source,
            split=split,
            max_samples=max_samples,
            require_features=require_features,
        )
        self.sequence_source = sequence_source
        self.minimum_frames = int(minimum_frames)
        self.maximum_frames = int(maximum_frames)

    # ------------------------------------------------------------------ #
    def _lookup_sequence(self, record: NOCAPBenchRecord) -> Tuple[np.ndarray, np.ndarray]:
        source = self.sequence_source
        if source is None:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        if isinstance(source, Mapping):
            entry = source.get(record.sample_id)
        else:
            entry = source.get_sequence(record.sample_id)
        if entry is None:
            return np.zeros((0, 0), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        if isinstance(entry, Mapping):
            frames = np.asarray(entry.get("frames"), dtype=np.float32)
            stamps = np.asarray(entry.get("timestamps", []), dtype=np.float32)
        elif isinstance(entry, (tuple, list)) and len(entry) == 2:
            frames = np.asarray(entry[0], dtype=np.float32)
            stamps = np.asarray(entry[1], dtype=np.float32)
        else:
            frames = np.asarray(entry, dtype=np.float32)
            stamps = np.asarray([], dtype=np.float32)
        if frames.ndim == 1 and frames.size:
            frames = frames[None, :]
        if stamps.size != frames.shape[0]:
            stamps = np.arange(frames.shape[0], dtype=np.float32)
        return frames, stamps

    def _budget(self, frames: np.ndarray, stamps: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        count = frames.shape[0]
        if count > self.maximum_frames:
            indices = np.linspace(0, count - 1, num=self.maximum_frames)
            keep = sorted({int(round(i)) for i in indices})
            frames, stamps = frames[keep], stamps[keep]
        return frames, stamps

    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        from src.ml.datasets import torch

        frames, stamps = self._lookup_sequence(record)
        frames, stamps = self._budget(frames, stamps)
        dim = int(frames.shape[1]) if frames.ndim == 2 and frames.size else 0

        if frames.shape[0] == 0:
            feature = torch.zeros((0, 0), dtype=torch.float32)
            timestamps = torch.zeros((0,), dtype=torch.float32)
            mask = torch.zeros((0,), dtype=torch.bool)
        else:
            pad = max(0, self.minimum_frames - frames.shape[0])
            if pad:
                frames = np.concatenate([frames, np.zeros((pad, dim), dtype=np.float32)], axis=0)
                stamps = np.concatenate([stamps, np.full((pad,), float(stamps[-1]) if stamps.size else 0.0)], axis=0)
            feature = torch.as_tensor(frames, dtype=torch.float32)
            timestamps = torch.as_tensor(stamps, dtype=torch.float32)
            mask = torch.ones(feature.shape[0], dtype=torch.bool)
            if pad:
                mask[-pad:] = False

        verdict = record.verdict
        index = VERDICT_TO_INDEX.get(verdict, IGNORE_INDEX) if verdict else IGNORE_INDEX
        return {
            "video_frame_features": feature,
            "timestamps": timestamps,
            "attention_mask": mask,
            "label": torch.tensor(int(index), dtype=torch.long),
            "has_label": torch.tensor(index != IGNORE_INDEX, dtype=torch.bool),
        }


__all__ = ["VideoDataset"]
