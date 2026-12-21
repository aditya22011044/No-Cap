"""Model 5 — Video Claim Verification Network (``video_verifier``).

Encodes a variable-length sequence of frame embeddings plus their timestamps,
adds timestamp-derived positional encodings and runs either a temporal
Transformer or a GRU (selected via the ``temporal_encoder`` / ``temporal.encoder``
config) with an attention mask for padded frames. Temporal attention pooling then
fuses the sequence representation with the claim embedding for a 3-class verdict.
"""

from __future__ import annotations

import math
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
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _require_torch()


def _num_heads(hidden_dim: int) -> int:
    for candidate in (8, 4, 2, 1):
        if hidden_dim % candidate == 0:
            return candidate
    return 1


class VideoClaimVerificationNetwork(_ModuleBase):
    """Temporal network for video claim verification (transformer or GRU)."""

    architecture_version: str = "1.0.0"

    def __init__(
        self,
        feature_dims: Mapping[str, int],
        hidden_dim: int = 512,
        num_classes: int = 3,
        dropout: float = 0.2,
        *,
        temporal_encoder: str = "transformer",
        num_layers: int = 2,
        default_frames: int = 16,
        minimum_frames: int = 8,
        maximum_frames: int = 32,
        adaptive_sampling: bool = True,
    ) -> None:
        _require_torch()
        super().__init__()
        self.feature_dims: Dict[str, int] = {k: int(v) for k, v in feature_dims.items()}
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.dropout = float(dropout)
        self.temporal_encoder = str(temporal_encoder).lower()
        if self.temporal_encoder not in {"transformer", "gru"}:
            raise ValidationError(f"Unknown temporal_encoder '{temporal_encoder}'.")
        self.num_layers = int(num_layers)
        self.default_frames = int(default_frames)
        self.minimum_frames = int(minimum_frames)
        self.maximum_frames = int(maximum_frames)
        self.adaptive_sampling = bool(adaptive_sampling)

        self.frame_dim = int(feature_dims.get("video_frame_features", 512))
        self.text_dim = int(feature_dims.get("text_features", 0))

        self.frame_proj = nn.Sequential(
            nn.Linear(self.frame_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.position_proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.input_dropout = nn.Dropout(dropout)

        if self.temporal_encoder == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=_num_heads(hidden_dim),
                dim_feedforward=4 * hidden_dim,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        else:
            self.encoder = nn.GRU(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=False,
            )

        self.pool_query = nn.Parameter(torch.zeros(hidden_dim))
        self.claim_proj = nn.Sequential(
            nn.Linear(max(1, self.text_dim), hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    # ------------------------------------------------------------------ #
    def _sinusoidal(self, timestamps: "Any", batch: int, steps: int) -> "Any":
        """Build sinusoidal positional encodings from normalised timestamps."""

        if timestamps is None:
            base = torch.arange(steps, device=self.pool_query.device, dtype=torch.float32)
            base = base.unsqueeze(0).expand(batch, -1)
        else:
            base = torch.as_tensor(timestamps, dtype=torch.float32, device=self.pool_query.device)
            if base.dim() == 1:
                base = base.unsqueeze(0).expand(batch, -1)
        dim = self.hidden_dim
        half = max(1, dim // 2)
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=base.device, dtype=torch.float32) / half
        )
        angles = base.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)  # [B, T, half]
        enc = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        return enc[..., :dim]

    def _validity_mask(self, attention_mask: Optional["Any"], batch: int, steps: int) -> "Any":
        if attention_mask is None:
            return torch.ones(batch, steps, dtype=torch.bool, device=self.pool_query.device)
        mask = torch.as_tensor(attention_mask, device=self.pool_query.device)
        if mask.dim() == 1:
            mask = mask.unsqueeze(0).expand(batch, -1)
        mask = mask.to(torch.bool)
        # Guarantee at least one valid frame to keep softmax / pooling finite.
        all_pad = ~mask.any(dim=1)
        if all_pad.any():
            mask = mask.clone()
            mask[all_pad, 0] = True
        return mask

    def forward(
        self,
        features: Mapping[str, Any],
        timestamps: Optional["Any"] = None,
        attention_mask: Optional["Any"] = None,
    ) -> Dict[str, Any]:
        _require_torch()
        frames = features.get("video_frame_features")
        if frames is None:
            raise ValidationError("Video verifier requires 'video_frame_features'.")
        if not torch.is_tensor(frames):
            frames = torch.as_tensor(frames)
        frames = frames.float()
        batch, steps = int(frames.shape[0]), int(frames.shape[1])

        valid = self._validity_mask(attention_mask, batch, steps)
        encoded = self.frame_proj(frames) + self.position_proj(self._sinusoidal(timestamps, batch, steps))
        encoded = self.input_dropout(encoded)

        if self.temporal_encoder == "transformer":
            padding_mask = ~valid
            sequence = self.encoder(encoded, src_key_padding_mask=padding_mask)
        else:
            lengths = valid.sum(dim=1).clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                encoded, lengths.cpu(), batch_first=True, enforce_sorted=False
            )
            sequence, _ = self.encoder(packed)
            sequence, _ = nn.utils.rnn.pad_packed_sequence(
                sequence, batch_first=True, total_length=steps
            )

        scores = (sequence @ self.pool_query) / math.sqrt(self.hidden_dim)
        scores = scores.masked_fill(~valid, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        temporal = (sequence * weights.unsqueeze(-1)).sum(dim=1)

        claim = self._claim_embedding(features, batch, frames.device, frames.dtype)
        logits = self.head(torch.cat([temporal, claim], dim=-1))
        probabilities = torch.softmax(logits, dim=-1)
        return {
            "logits": logits,
            "probabilities": probabilities,
            "embeddings": temporal,
            "temporal_attention": weights,
            "sequence": sequence,
        }

    def _claim_embedding(self, features: Mapping[str, Any], batch: int, device: "Any", dtype: "Any") -> "Any":
        value = features.get("text_features")
        width = max(1, self.text_dim)
        if value is None:
            raw = torch.zeros(batch, width, device=device, dtype=dtype)
        else:
            if not torch.is_tensor(value):
                value = torch.as_tensor(value)
            raw = value.to(device=device, dtype=dtype)
            if raw.dim() == 1:
                raw = raw.unsqueeze(0)
            if raw.shape[-1] != width:
                raw = _fit_dim(raw, width)
        return self.claim_proj(raw)

    def predict(
        self,
        features: Mapping[str, Any],
        timestamps: Optional["Any"] = None,
        attention_mask: Optional["Any"] = None,
    ) -> Dict[str, Any]:
        with torch.no_grad():
            out = self.forward(features, timestamps=timestamps, attention_mask=attention_mask)
        indices = out["logits"].argmax(dim=-1).tolist()
        return {
            "verdict_index": indices,
            "verdict": [VERDICTS[i] for i in indices],
            "probabilities": out["probabilities"].tolist(),
            "logits": out["logits"].tolist(),
        }

    # ------------------------------------------------------------------ #
    @classmethod
    def from_feature_schema(cls, schema: FeatureSchema, **cfg: Any) -> "VideoClaimVerificationNetwork":
        groups = cfg.get("feature_modules")
        keys = groups or schema.groups()
        dims = {g: schema.dim(g) for g in keys if schema.has(g)}
        temporal = cfg.get("temporal", {}) if isinstance(cfg.get("temporal"), Mapping) else {}
        return cls(
            feature_dims=dims,
            hidden_dim=int(cfg.get("hidden_dim", 512)),
            num_classes=int(cfg.get("num_classes", 3)),
            dropout=float(cfg.get("dropout", 0.2)),
            temporal_encoder=str(cfg.get("temporal_encoder", temporal.get("encoder", "transformer"))),
            default_frames=int(cfg.get("default_frames", temporal.get("default_frames", 16))),
            minimum_frames=int(cfg.get("minimum_frames", temporal.get("minimum_frames", 8))),
            maximum_frames=int(cfg.get("maximum_frames", temporal.get("maximum_frames", 32))),
            adaptive_sampling=bool(cfg.get("adaptive_sampling", temporal.get("adaptive_sampling", True))),
        )

    def config_dict(self) -> Dict[str, Any]:
        return {
            "architecture": type(self).__name__,
            "architecture_version": self.architecture_version,
            "feature_dims": dict(self.feature_dims),
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "dropout": self.dropout,
            "temporal_encoder": self.temporal_encoder,
            "default_frames": self.default_frames,
            "minimum_frames": self.minimum_frames,
            "maximum_frames": self.maximum_frames,
            "adaptive_sampling": self.adaptive_sampling,
        }


def _fit_dim(tensor: "Any", dim: int) -> "Any":
    if tensor.shape[-1] == dim:
        return tensor
    if tensor.shape[-1] > dim:
        return tensor[..., :dim]
    pad = torch.zeros(
        *tensor.shape[:-1], dim - tensor.shape[-1], device=tensor.device, dtype=tensor.dtype
    )
    return torch.cat([tensor, pad], dim=-1)
