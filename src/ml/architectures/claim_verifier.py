"""Model 1 — Multimodal Claim Verification Network (``claim_verifier``).

Projects visual, textual and structured-evidence feature groups into a shared
space, fuses them with a gated attention mechanism and predicts a mutually
exclusive 3-class factual verdict:

``SUPPORTED`` / ``CONTRADICTED`` / ``INSUFFICIENT_EVIDENCE``.

The network is constructed purely from the feature dimensions declared by a
:class:`~src.ml.features.feature_schema.FeatureSchema`, so training never
hard-codes encoder widths.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

from src.ml.features.feature_schema import FeatureSchema
from src.utils.errors import DependencyError, ValidationError
from src.verification.taxonomy import VERDICTS

try:  # PyTorch is an environment-managed dependency; import it lazily.
    import torch
    from torch import nn
except Exception:  # pragma: no cover - torch optional at import time
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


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
        """Placeholder base used when torch is unavailable at import time."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


#: Feature groups fused by the visual branch.
VISUAL_GROUPS: tuple[str, ...] = ("clip_features", "region_features")
#: Feature groups fused by the textual branch.
TEXT_GROUPS: tuple[str, ...] = ("text_features",)
#: Feature groups fused by the structured-evidence branch.
EVIDENCE_GROUPS: tuple[str, ...] = (
    "detection_features",
    "count_features",
    "attribute_features",
    "relationship_features",
    "quality_features",
    "evidence_features",
    "segmentation_features",
)


def _fit_dim(tensor: "Any", dim: int) -> "Any":
    """Pad or slice the last dimension of ``tensor`` to exactly ``dim``."""

    if tensor.shape[-1] == dim:
        return tensor
    if tensor.shape[-1] > dim:
        return tensor[..., :dim]
    pad = torch.zeros(
        *tensor.shape[:-1],
        dim - tensor.shape[-1],
        device=tensor.device,
        dtype=tensor.dtype,
    )
    return torch.cat([tensor, pad], dim=-1)


def _num_heads(hidden_dim: int) -> int:
    for candidate in (8, 4, 2, 1):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


class MultimodalClaimVerificationNetwork(_ModuleBase):
    """Gated multimodal fusion network for 3-class claim verification."""

    architecture_version: str = "1.0.0"

    def __init__(
        self,
        feature_dims: Mapping[str, int],
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.2,
        *,
        visual_groups: Sequence[str] = VISUAL_GROUPS,
        text_groups: Sequence[str] = TEXT_GROUPS,
        evidence_groups: Sequence[str] = EVIDENCE_GROUPS,
    ) -> None:
        _require_torch()
        super().__init__()
        self.feature_dims: Dict[str, int] = {k: int(v) for k, v in feature_dims.items()}
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)

        self._visual_groups = [g for g in visual_groups if self.feature_dims.get(g, 0) > 0]
        self._text_groups = [g for g in text_groups if self.feature_dims.get(g, 0) > 0]
        self._evidence_groups = [g for g in evidence_groups if self.feature_dims.get(g, 0) > 0]

        self._visual_width = max(1, sum(self.feature_dims[g] for g in self._visual_groups))
        self._text_width = max(1, sum(self.feature_dims[g] for g in self._text_groups))
        self._evidence_width = max(1, sum(self.feature_dims[g] for g in self._evidence_groups))

        self.visual_proj = self._projection(self._visual_width, hidden_dim, dropout)
        self.text_proj = self._projection(self._text_width, hidden_dim, dropout)
        self.evidence_proj = self._projection(self._evidence_width, hidden_dim, dropout)

        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=_num_heads(hidden_dim),
            dropout=dropout,
            batch_first=True,
        )
        self.gate = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    # ------------------------------------------------------------------ #
    @staticmethod
    def _projection(in_dim: int, out_dim: int, dropout: float) -> "Any":
        return nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _reference(self, features: Mapping[str, Any]) -> Optional["Any"]:
        for value in features.values():
            if torch.is_tensor(value) and value.dim() >= 1:
                return value
        return None

    def _gather(
        self,
        features: Mapping[str, Any],
        groups: Sequence[str],
        ref: "Any",
        width: int,
    ) -> "Any":
        parts: List["Any"] = []
        for group in groups:
            want = self.feature_dims[group]
            value = features.get(group)
            if value is None:
                parts.append(
                    torch.zeros(ref.shape[0], want, device=ref.device, dtype=ref.dtype)
                )
                continue
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            value = value.to(device=ref.device, dtype=ref.dtype)
            if value.dim() == 1:
                value = value.unsqueeze(0)
            parts.append(_fit_dim(value, want))
        if not parts:
            return torch.zeros(ref.shape[0], width, device=ref.device, dtype=ref.dtype)
        return torch.cat(parts, dim=-1)

    def forward(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        """Run the network; returns logits, probabilities and fused embeddings."""

        _require_torch()
        ref = self._reference(features)
        if ref is None:
            raise ValidationError("Claim verifier received no feature tensors.")

        visual = self.visual_proj(self._gather(features, self._visual_groups, ref, self._visual_width))
        text = self.text_proj(self._gather(features, self._text_groups, ref, self._text_width))
        evidence = self.evidence_proj(
            self._gather(features, self._evidence_groups, ref, self._evidence_width)
        )

        tokens = torch.stack([visual, text, evidence], dim=1)  # [B, 3, H]
        attended, _ = self.attention(tokens, tokens, tokens)
        pooled = tokens.mean(dim=1)
        attended_pooled = attended.mean(dim=1)
        gate = self.gate(torch.cat([pooled, attended_pooled], dim=-1))
        fused = gate * attended_pooled + (1.0 - gate) * pooled

        logits = self.head(fused)
        probabilities = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "embeddings": fused,
            "modality_tokens": tokens,
        }

    def predict(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        """Return verdict labels alongside calibrated head probabilities."""

        with torch.no_grad():
            out = self.forward(features)
        indices = out["logits"].argmax(dim=-1).tolist()
        verdicts = [VERDICTS[i] for i in indices]
        return {
            "verdict_index": indices,
            "verdict": verdicts,
            "probabilities": out["probabilities"].tolist(),
            "logits": out["logits"].tolist(),
        }

    # ------------------------------------------------------------------ #
    @classmethod
    def from_feature_schema(cls, schema: FeatureSchema, **cfg: Any) -> "MultimodalClaimVerificationNetwork":
        """Build the network from a feature schema and a model config dict."""

        groups = cfg.get("feature_modules")
        dims = {
            group: schema.dim(group)
            for group in (groups or schema.groups())
            if schema.has(group)
        }
        return cls(
            feature_dims=dims,
            hidden_dim=int(cfg.get("hidden_dim", 512)),
            num_classes=int(cfg.get("num_classes", 3)),
            dropout=float(cfg.get("dropout", 0.2)),
        )

    def config_dict(self) -> Dict[str, Any]:
        """JSON-serialisable construction config for manifests."""

        return {
            "architecture": type(self).__name__,
            "architecture_version": self.architecture_version,
            "feature_dims": dict(self.feature_dims),
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout,
        }
