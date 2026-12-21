"""Region / box-text similarity features.

Crops each candidate region from an image, embeds it with the shared image
encoder and compares it against the claim text embedding. Aggregated similarity
statistics form the ``region_features`` group consumed by the claim verifier and
the grounding verifier.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.ml.features.image_encoder import ImageEncoder, l2_normalize
from src.ml.features.text_encoder import TextEncoder

#: Fixed width produced by :meth:`RegionTextEncoder.aggregate`.
REGION_FEATURE_DIM = 8


def _clip_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    if max(x1, y1, x2, y2) <= 1.0:  # normalised coordinates
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    ix1 = int(max(0, min(width - 1, round(x1))))
    iy1 = int(max(0, min(height - 1, round(y1))))
    ix2 = int(max(ix1 + 1, min(width, round(x2))))
    iy2 = int(max(iy1 + 1, min(height, round(y2))))
    return ix1, iy1, ix2, iy2


class RegionTextEncoder:
    """Compute region-vs-text similarity features using shared encoders."""

    def __init__(
        self,
        image_encoder: ImageEncoder,
        text_encoder: TextEncoder,
        *,
        top_k: int = 3,
    ) -> None:
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        self.top_k = int(top_k)

    def region_similarities(
        self,
        image: Any,
        boxes: Sequence[Sequence[float]],
        text: str,
    ) -> np.ndarray:
        """Return a cosine similarity per box (empty array when no boxes)."""

        if not boxes:
            return np.zeros((0,), dtype=np.float32)
        from PIL import Image

        pil = image if isinstance(image, Image.Image) else Image.open(image)
        pil = pil.convert("RGB")
        width, height = pil.size
        crops: List[Any] = []
        for box in boxes:
            x1, y1, x2, y2 = _clip_box(box, width, height)
            crops.append(pil.crop((x1, y1, x2, y2)))
        region_emb = l2_normalize(self.image_encoder.encode_images(crops))
        text_emb = None
        if hasattr(self.image_encoder, "encode_texts"):
            try:
                text_vecs = self.image_encoder.encode_texts([text or ""])
                if text_vecs.shape[-1] == region_emb.shape[-1]:
                    text_emb = l2_normalize(text_vecs)[0]
            except Exception:
                text_emb = None
        if text_emb is None:
            text_emb = l2_normalize(self.text_encoder.encode([text or ""]))[0]
        if region_emb.shape[-1] != text_emb.shape[-1]:
            raise ValueError(
                f"Region image dim ({region_emb.shape[-1]}) != text dim ({text_emb.shape[-1]})."
            )
        return (region_emb @ text_emb).astype(np.float32)

    def aggregate(self, similarities: Sequence[float]) -> Dict[str, float]:
        """Summarise per-region similarities into fixed-width scalar features."""

        sims = np.asarray(similarities, dtype=np.float32)
        if sims.size == 0:
            return {
                "region_sim_max": 0.0,
                "region_sim_mean": 0.0,
                "region_sim_std": 0.0,
                "region_sim_min": 0.0,
                "region_sim_topk_mean": 0.0,
                "region_count": 0.0,
                "region_sim_positive_frac": 0.0,
                "region_sim_spread": 0.0,
            }
        ordered = np.sort(sims)[::-1]
        topk = ordered[: self.top_k]
        return {
            "region_sim_max": float(ordered[0]),
            "region_sim_mean": float(sims.mean()),
            "region_sim_std": float(sims.std()),
            "region_sim_min": float(ordered[-1]),
            "region_sim_topk_mean": float(topk.mean()),
            "region_count": float(sims.size),
            "region_sim_positive_frac": float((sims > 0).mean()),
            "region_sim_spread": float(ordered[0] - ordered[-1]),
        }

    def features(
        self,
        image: Any,
        boxes: Sequence[Sequence[float]],
        text: Optional[str],
    ) -> Dict[str, float]:
        """Convenience: similarities + aggregation in one call."""

        sims = self.region_similarities(image, boxes, text or "")
        return self.aggregate(sims)


#: Ordered feature names emitted by :meth:`RegionTextEncoder.aggregate`.
REGION_FEATURE_NAMES: tuple[str, ...] = (
    "region_sim_max",
    "region_sim_mean",
    "region_sim_std",
    "region_sim_min",
    "region_sim_topk_mean",
    "region_count",
    "region_sim_positive_frac",
    "region_sim_spread",
)


__all__: List[str] = ["RegionTextEncoder", "REGION_FEATURE_DIM", "REGION_FEATURE_NAMES"]
