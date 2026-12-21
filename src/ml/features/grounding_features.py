"""Grounding features derived from Grounding-DINO / SAM 2 outputs.

Converts raw detector outputs (boxes, scores, region/mask-text similarities,
mask geometry, distractor similarity and model agreement) into the fixed-width
``detection_features`` / ``segmentation_features`` scalar vector consumed by the
claim verifier and grounding verifier.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

#: Canonical order of scalar grounding features (kept in sync with the
#: ``grounding_verifier`` architecture's ``GROUNDING_SCALAR_FEATURES``).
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


def bbox_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_aspect(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    width = abs(x2 - x1)
    height = abs(y2 - y1)
    return float(width / height) if height > 0 else 0.0


def mask_compactness(mask: "Any") -> float:
    """Isoperimetric compactness ``4*pi*area/perimeter^2`` in ``[0, 1]``."""

    import cv2

    array = np.asarray(mask).astype(np.uint8)
    if array.ndim == 3:
        array = array[..., 0]
    contours, _ = cv2.findContours(array, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    if perimeter <= 0:
        return 0.0
    return float(min(1.0, 4.0 * math.pi * area / (perimeter * perimeter)))


class GroundingFeatureExtractor:
    """Compute the canonical grounding scalar vector from detector outputs."""

    def __init__(self, *, top_k: int = 3) -> None:
        self.top_k = int(top_k)

    def compute(
        self,
        *,
        boxes: Optional[Sequence[Sequence[float]]] = None,
        scores: Optional[Sequence[float]] = None,
        image_size: Optional[tuple[int, int]] = None,
        region_text_similarities: Optional[Sequence[float]] = None,
        mask_text_similarities: Optional[Sequence[float]] = None,
        mask_area_ratios: Optional[Sequence[float]] = None,
        masks: Optional[Sequence["Any"]] = None,
        distractor_similarity: float = 0.0,
        model_agreement: float = 1.0,
        image_quality: float = 1.0,
    ) -> Dict[str, float]:
        score_list = list(scores or [])
        box_list = list(boxes or [])
        image_area = float(image_size[0] * image_size[1]) if image_size else 0.0

        dino_score = max(score_list) if score_list else 0.0
        region_sim = max(region_text_similarities) if region_text_similarities else 0.0
        mask_sim = max(mask_text_similarities) if mask_text_similarities else region_sim

        if mask_area_ratios:
            mask_area = max(mask_area_ratios)
        elif masks:
            mask_area = float(np.mean([np.asarray(m).mean() for m in masks]))
        else:
            mask_area = 0.0

        if box_list:
            top = max(box_list, key=bbox_area)
            bbox_area_ratio = bbox_area(top) / image_area if image_area > 0 else 0.0
            aspect = bbox_aspect(top)
        else:
            bbox_area_ratio, aspect = 0.0, 0.0

        if masks:
            compact = float(np.mean([mask_compactness(m) for m in masks]))
        else:
            compact = 0.0

        return {
            "dino_score": float(dino_score),
            "region_text_similarity": float(region_sim),
            "mask_text_similarity": float(mask_sim),
            "mask_area_ratio": float(mask_area),
            "bbox_area_ratio": float(bbox_area_ratio),
            "bbox_aspect_ratio": float(aspect),
            "mask_compactness": float(compact),
            "distractor_similarity": float(distractor_similarity),
            "model_agreement": float(model_agreement),
            "image_quality": float(image_quality),
        }

    def to_vector(self, features: Mapping[str, float]) -> np.ndarray:
        """Return the scalar features as a fixed-order float32 vector."""

        return np.asarray(
            [float(features.get(name, 0.0)) for name in GROUNDING_SCALAR_FEATURES],
            dtype=np.float32,
        )

    @staticmethod
    def names() -> tuple[str, ...]:
        return GROUNDING_SCALAR_FEATURES


def grounding_feature_names() -> List[str]:
    return list(GROUNDING_SCALAR_FEATURES)


__all__: List[str] = [
    "GroundingFeatureExtractor",
    "GROUNDING_SCALAR_FEATURES",
    "grounding_feature_names",
    "bbox_area",
    "bbox_aspect",
    "mask_compactness",
]
