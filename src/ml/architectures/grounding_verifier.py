"""Model 4 — Grounding & Segmentation Reliability Classifier.

Consumes Grounding-DINO detection signals, region-text and mask-text similarity,
mask area ratios, bbox/mask geometry, distractor similarity, model agreement and
image-quality features and predicts a grounding-reliability class over
:data:`~src.verification.taxonomy.GROUNDING_LABELS`:

``VALID_GROUNDING`` / ``INCORRECT_GROUNDING`` / ``DISTRACTOR_CONFUSION`` /
``INSUFFICIENT_EVIDENCE``.

Ground-truth IoU/Dice are used for supervision only and are never runtime inputs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.ml.features.feature_schema import FeatureSchema
from src.utils.errors import DependencyError, ValidationError
from src.verification.taxonomy import GROUNDING_LABELS

try:  # PyTorch is an environment-managed dependency; import it lazily.
    import torch
    from torch import nn
except Exception:  # pragma: no cover - torch optional at import time
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

DEFAULT_FEATURE_GROUPS: tuple[str, ...] = (
    "detection_features",
    "clip_features",
    "segmentation_features",
    "quality_features",
)

#: Canonical scalar grounding features produced by ``grounding_features.py``.
GROUNDING_SCALAR_FEATURES: tuple[str, ...] = (
    "dino_score",
    "region_text_similarity",
    "mask_text_similarity",
    "mask_area_ratio",
    "bbox_area_ratio",
    "bbox_aspect_ratio",
    "mask_compactness",
    "distractor_similarity",
    "model_agreement",
    "image_quality",
)


def _require_torch() -> None:
    if torch is None or nn is None:  # pragma: no cover
        raise DependencyError(
            "PyTorch is required for the custom architectures.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        )


if nn is not None:  # pragma: no cover - trivial branch
    _ModuleBase = nn.Module
else:  # pragma: no cover - torch optional

    class _ModuleBase:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def _fit_dim(tensor: "Any", dim: int) -> "Any":
    if tensor.shape[-1] == dim:
        return tensor
    if tensor.shape[-1] > dim:
        return tensor[..., :dim]
    pad = torch.zeros(
        *tensor.shape[:-1], dim - tensor.shape[-1], device=tensor.device, dtype=tensor.dtype
    )
    return torch.cat([tensor, pad], dim=-1)


class GroundingReliabilityClassifier(_ModuleBase):
    """Classifier over grounding-reliability labels with a residual MLP head."""

    architecture_version: str = "1.0.0"

    def __init__(
        self,
        feature_dims: Mapping[str, int],
        hidden_dim: int = 256,
        dropout: float = 0.2,
        *,
        num_classes: int = 4,
        labels: Sequence[str] = GROUNDING_LABELS,
        feature_groups: Sequence[str] = DEFAULT_FEATURE_GROUPS,
    ) -> None:
        _require_torch()
        super().__init__()
        self.feature_dims: Dict[str, int] = {k: int(v) for k, v in feature_dims.items()}
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.labels: List[str] = list(labels)
        self.num_classes = int(num_classes) if num_classes else len(self.labels)

        self._groups = [g for g in feature_groups if self.feature_dims.get(g, 0) > 0]
        self._group_width = sum(self.feature_dims[g] for g in self._groups)
        self.scalar_input_dim = int(feature_dims.get("grounding_scalars", 0))
        self._input_width = max(1, self._group_width + self.scalar_input_dim)

        self.stem = nn.Sequential(
            nn.Linear(self._input_width, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.body = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Linear(hidden_dim, self.num_classes)

    def _reference(self, features: Mapping[str, Any]) -> Optional["Any"]:
        for value in features.values():
            if torch.is_tensor(value) and value.dim() >= 1:
                return value
        return None

    def _gather(self, features: Mapping[str, Any], ref: "Any") -> "Any":
        parts: List["Any"] = []
        for group in self._groups:
            want = self.feature_dims[group]
            value = features.get(group)
            if value is None:
                parts.append(torch.zeros(ref.shape[0], want, device=ref.device, dtype=ref.dtype))
                continue
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(device=ref.device, dtype=ref.dtype)
            if value.dim() == 1:
                value = value.unsqueeze(0)
            parts.append(_fit_dim(value, want))
        if self.scalar_input_dim > 0:
            scalar = features.get("grounding_scalars")
            if scalar is None:
                parts.append(
                    torch.zeros(ref.shape[0], self.scalar_input_dim, device=ref.device, dtype=ref.dtype)
                )
            else:
                if not torch.is_tensor(scalar):
                    scalar = torch.as_tensor(scalar)
                scalar = scalar.to(device=ref.device, dtype=ref.dtype)
                if scalar.dim() == 1:
                    scalar = scalar.unsqueeze(0)
                parts.append(_fit_dim(scalar, self.scalar_input_dim))
        if not parts:
            return torch.zeros(ref.shape[0], self._input_width, device=ref.device, dtype=ref.dtype)
        return torch.cat(parts, dim=-1)

    def forward(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        _require_torch()
        ref = self._reference(features)
        if ref is None:
            raise ValidationError("Grounding verifier received no feature tensors.")
        hidden = self.body(self.stem(self._gather(features, ref)))
        logits = self.head(hidden)
        probabilities = torch.softmax(logits, dim=-1)
        return {"logits": logits, "probabilities": probabilities, "embeddings": hidden}

    def predict(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        with torch.no_grad():
            out = self.forward(features)
        indices = out["logits"].argmax(dim=-1).tolist()
        return {
            "grounding_index": indices,
            "grounding": [self.labels[i] for i in indices],
            "probabilities": out["probabilities"].tolist(),
            "logits": out["logits"].tolist(),
        }

    # ------------------------------------------------------------------ #
    @classmethod
    def from_feature_schema(cls, schema: FeatureSchema, **cfg: Any) -> "GroundingReliabilityClassifier":
        groups = cfg.get("feature_modules")
        dims = {g: schema.dim(g) for g in (groups or schema.groups()) if schema.has(g)}
        if "scalar_features" in cfg and bool(cfg.get("scalar_features")):
            dims["grounding_scalars"] = len(GROUNDING_SCALAR_FEATURES)
        return cls(
            feature_dims=dims,
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            dropout=float(cfg.get("dropout", 0.2)),
            num_classes=int(cfg.get("num_classes", 4)),
            labels=cfg.get("labels", GROUNDING_LABELS),
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "architecture": type(self).__name__,
            "architecture_version": self.architecture_version,
            "feature_dims": dict(self.feature_dims),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "num_classes": self.num_classes,
            "labels": list(self.labels),
        }
