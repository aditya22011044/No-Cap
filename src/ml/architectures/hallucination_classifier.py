"""Model 2 — Hallucination Type Classifier (``hallucination_classifier``).

A multi-label head over :data:`~src.verification.taxonomy.HALLUCINATION_CATEGORIES`.
Trained with ``BCEWithLogitsLoss`` and supports per-element label masks so that
missing or partially annotated categories never contribute gradient. At
inference, per-category thresholds (produced by calibration) turn sigmoid
probabilities into binary predictions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.ml.features.feature_schema import FeatureSchema
from src.utils.errors import DependencyError, ValidationError
from src.verification.taxonomy import HALLUCINATION_CATEGORIES

try:  # PyTorch is an environment-managed dependency; import it lazily.
    import torch
    from torch import nn
except Exception:  # pragma: no cover - torch optional at import time
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

DEFAULT_FEATURE_GROUPS: tuple[str, ...] = (
    "clip_features",
    "text_features",
    "evidence_features",
    "detection_features",
    "attribute_features",
    "count_features",
    "relationship_features",
    "quality_features",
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


class HallucinationTypeClassifier(_ModuleBase):
    """Multi-label hallucination-category classifier with masked BCE loss."""

    architecture_version: str = "1.0.0"

    def __init__(
        self,
        feature_dims: Mapping[str, int],
        hidden_dim: int = 512,
        dropout: float = 0.2,
        *,
        categories: Sequence[str] = HALLUCINATION_CATEGORIES,
        feature_groups: Sequence[str] = DEFAULT_FEATURE_GROUPS,
        positive_weight: Optional[float] = None,
    ) -> None:
        _require_torch()
        super().__init__()
        self.feature_dims: Dict[str, int] = {k: int(v) for k, v in feature_dims.items()}
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.categories: List[str] = list(categories)
        self.num_categories = len(self.categories)

        self._groups = [g for g in feature_groups if self.feature_dims.get(g, 0) > 0]
        self._input_width = max(1, sum(self.feature_dims[g] for g in self._groups))

        self.encoder = nn.Sequential(
            nn.Linear(self._input_width, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Linear(hidden_dim, self.num_categories)

        self._criterion = nn.BCEWithLogitsLoss(reduction="none")
        self._pos_weight_value = positive_weight

    # ------------------------------------------------------------------ #
    def build_loss(self) -> "Any":
        """Return a BCEWithLogits criterion (per-element, masked by the caller)."""

        if self._pos_weight_value is None:
            return nn.BCEWithLogitsLoss(reduction="none")
        pos_weight = torch.full((self.num_categories,), float(self._pos_weight_value))
        return nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)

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
        if not parts:
            return torch.zeros(ref.shape[0], self._input_width, device=ref.device, dtype=ref.dtype)
        return torch.cat(parts, dim=-1)

    def forward(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        _require_torch()
        ref = self._reference(features)
        if ref is None:
            raise ValidationError("Hallucination classifier received no feature tensors.")
        encoded = self.encoder(self._gather(features, ref))
        logits = self.head(encoded)
        probabilities = torch.sigmoid(logits)
        return {"logits": logits, "probabilities": probabilities, "embeddings": encoded}

    def compute_loss(
        self,
        logits: "Any",
        targets: "Any",
        label_mask: Optional["Any"] = None,
    ) -> "Any":
        """Masked BCE-with-logits loss.

        ``targets`` is a multi-hot matrix ``[B, C]``. ``label_mask`` shares the
        shape and marks annotated entries (``1`` = valid, ``0`` = ignore).
        """

        _require_torch()
        raw = self._criterion(logits, targets.float())
        if label_mask is None:
            return raw.mean()
        mask = label_mask.float()
        denom = mask.sum().clamp(min=1.0)
        return (raw * mask).sum() / denom

    def predict(
        self,
        features: Mapping[str, Any],
        thresholds: Optional[Mapping[str, float] | Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Predict multi-hot categories using per-category thresholds."""

        with torch.no_grad():
            out = self.forward(features)
        probs = out["probabilities"]
        threshold_vec = self._threshold_vector(thresholds, probs.device, probs.dtype)
        binary = (probs >= threshold_vec).to(torch.int64)
        rows = binary.tolist()
        prob_rows = probs.tolist()
        active = [[self.categories[i] for i, v in enumerate(row) if v == 1] for row in rows]
        return {
            "probabilities": prob_rows,
            "predictions": rows,
            "categories": active,
            "thresholds": threshold_vec.tolist(),
        }

    def _threshold_vector(
        self,
        thresholds: Optional[Mapping[str, float] | Sequence[float]],
        device: "Any",
        dtype: "Any",
    ) -> "Any":
        if thresholds is None:
            return torch.full((self.num_categories,), 0.5, device=device, dtype=dtype)
        if isinstance(thresholds, Mapping):
            values = [float(thresholds.get(cat, 0.5)) for cat in self.categories]
        else:
            values = [float(v) for v in thresholds]
            if len(values) != self.num_categories:
                raise ValidationError(
                    f"Expected {self.num_categories} thresholds, got {len(values)}."
                )
        return torch.tensor(values, device=device, dtype=dtype)

    # ------------------------------------------------------------------ #
    @classmethod
    def from_feature_schema(cls, schema: FeatureSchema, **cfg: Any) -> "HallucinationTypeClassifier":
        groups = cfg.get("feature_modules")
        dims = {g: schema.dim(g) for g in (groups or schema.groups()) if schema.has(g)}
        return cls(
            feature_dims=dims,
            hidden_dim=int(cfg.get("hidden_dim", 512)),
            dropout=float(cfg.get("dropout", 0.2)),
            categories=cfg.get("labels", HALLUCINATION_CATEGORIES),
            positive_weight=cfg.get("positive_weight"),
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "architecture": type(self).__name__,
            "architecture_version": self.architecture_version,
            "feature_dims": dict(self.feature_dims),
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "categories": list(self.categories),
        }
