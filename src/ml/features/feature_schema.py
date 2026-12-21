"""Feature schema — the CONTRACT between feature extraction and model training.

Feature extraction (notebook 04) writes shards whose layout is described by a
:class:`FeatureSchema`. Training notebooks load the schema, build model input
dimensions dynamically and record the schema hash inside every checkpoint so
that features cannot be silently reused after an encoder or preprocessing change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

from src.utils.io import stable_hash

# Canonical feature groups. Each maps to a fixed-width vector per sample, except
# the three sequence groups whose widths are marked with a trailing dimension.
FEATURE_GROUPS: tuple[str, ...] = (
    "clip_features",        # global image embedding
    "text_features",        # claim text embedding
    "region_features",      # mean-pooled region embeddings
    "detection_features",   # detection statistics
    "count_features",       # object-count signals
    "attribute_features",   # attribute-match signals
    "relationship_features",  # relationship/scene-graph signals
    "quality_features",     # image quality
    "evidence_features",    # evidence availability/coverage/disagreement
    "segmentation_features",  # mask geometry/reliability signals
    "video_frame_features",  # (T, D) per-frame embeddings for video models
)

# Default dimensionalities (encoder-derived). Overridable per encoder.
DEFAULT_DIMENSIONS: Dict[str, int] = {
    "clip_features": 512,
    "text_features": 384,
    "region_features": 512,
    "detection_features": 16,
    "count_features": 8,
    "attribute_features": 32,
    "relationship_features": 32,
    "quality_features": 12,
    "evidence_features": 16,
    "segmentation_features": 16,
    "video_frame_features": 512,
}


@dataclass
class FeatureSchema:
    """Describes the feature vectors available for model training."""

    version: str = "1.0"
    dtype: str = "float16"
    dimensions: Dict[str, int] = field(default_factory=lambda: dict(DEFAULT_DIMENSIONS))
    encoders: Dict[str, str] = field(default_factory=dict)
    preprocessing: Dict[str, Any] = field(default_factory=dict)

    def dim(self, group: str) -> int:
        return int(self.dimensions[group])

    def has(self, group: str) -> bool:
        return group in self.dimensions and self.dimensions[group] > 0

    def groups(self) -> tuple[str, ...]:
        return tuple(g for g in FEATURE_GROUPS if self.has(g))

    def selected(self, groups: Optional[Mapping[str, int] | list[str]] = None) -> "FeatureSchema":
        """Return a copy restricted to ``groups`` (used for model-specific features)."""

        if groups is None:
            return self
        keys = list(groups.keys()) if isinstance(groups, Mapping) else list(groups)
        dims = {k: self.dimensions.get(k, DEFAULT_DIMENSIONS.get(k, 0)) for k in keys}
        return FeatureSchema(
            version=self.version,
            dtype=self.dtype,
            dimensions=dims,
            encoders={k: v for k, v in self.encoders.items() if k in dims},
            preprocessing=dict(self.preprocessing),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "dtype": self.dtype,
            "dimensions": dict(self.dimensions),
            "encoders": dict(self.encoders),
            "preprocessing": dict(self.preprocessing),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FeatureSchema":
        return cls(
            version=data.get("version", "1.0"),
            dtype=data.get("dtype", "float16"),
            dimensions=dict(data.get("dimensions", DEFAULT_DIMENSIONS)),
            encoders=dict(data.get("encoders", {})),
            preprocessing=dict(data.get("preprocessing", {})),
        )

    def hash(self) -> str:
        """Stable hash of the schema (stored in checkpoints and caches)."""

        return stable_hash(self.to_dict())[:16]
