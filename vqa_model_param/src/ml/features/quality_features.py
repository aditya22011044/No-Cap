"""Image-quality and degradation features.

Computes sharpness, brightness, contrast, colourfulness, edge density, entropy,
resolution and occlusion-proxy indicators. ``opencv`` is used when available
(for Laplacian sharpness and edge density) with a NumPy-only fallback.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

#: Canonical order of quality features (matches ``DEFAULT_DIMENSIONS`` width 12).
QUALITY_FEATURE_NAMES: tuple[str, ...] = (
    "sharpness",
    "brightness",
    "contrast",
    "saturation",
    "colorfulness",
    "edge_density",
    "entropy",
    "dark_fraction",
    "bright_fraction",
    "aspect_ratio",
    "resolution_norm",
    "noise_estimate",
)


def _to_gray_and_rgb(image: Any) -> tuple[np.ndarray, np.ndarray]:
    from PIL import Image

    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    else:
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        pil = Image.fromarray(array).convert("RGB")
    rgb = np.asarray(pil, dtype=np.float32)
    gray = np.asarray(pil.convert("L"), dtype=np.float32)
    return gray, rgb


def _entropy(gray: np.ndarray) -> float:
    hist, _ = np.histogram(gray, bins=256, range=(0, 255), density=False)
    total = hist.sum()
    if total == 0:
        return 0.0
    probs = hist[hist > 0] / total
    return float(-(probs * np.log2(probs)).sum() / 8.0)  # normalised to [0, 1]


class QualityFeatureExtractor:
    """Extract the fixed-width ``quality_features`` vector from an image."""

    def __init__(self, *, ref_resolution: int = 1080) -> None:
        self.ref_resolution = int(ref_resolution)

    def compute(self, image: Any) -> Dict[str, float]:
        gray, rgb = _to_gray_and_rgb(image)
        height, width = gray.shape[:2]

        try:
            import cv2

            lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            edges = cv2.Canny(gray.astype(np.uint8), 100, 200)
            edge_density = float((edges > 0).mean())
        except Exception:  # pragma: no cover - opencv optional
            gx = np.diff(gray, axis=1)
            gy = np.diff(gray, axis=0)
            lap_var = float(np.var(gx) + np.var(gy))
            edge_density = float((np.abs(gx) > 30).mean())

        brightness = float(gray.mean() / 255.0)
        contrast = float(gray.std() / 255.0)
        max_rgb = rgb.max(axis=-1)
        min_rgb = rgb.min(axis=-1)
        saturation = float(((max_rgb - min_rgb) / np.clip(max_rgb, 1e-6, None)).mean())
        rg = rgb[..., 0] - rgb[..., 1]
        yb = 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
        colorfulness = float((np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)) / 255.0)
        entropy = _entropy(gray)
        dark_fraction = float((gray < 30).mean())
        bright_fraction = float((gray > 225).mean())
        aspect_ratio = float(np.log(max(width, 1) / max(height, 1)))
        resolution_norm = float(min(width, height) / self.ref_resolution)
        noise = float(np.mean(np.abs(np.diff(gray, axis=1))) / 255.0)

        return {
            "sharpness": float(np.log1p(max(lap_var, 0.0))),
            "brightness": brightness,
            "contrast": contrast,
            "saturation": saturation,
            "colorfulness": colorfulness,
            "edge_density": edge_density,
            "entropy": entropy,
            "dark_fraction": dark_fraction,
            "bright_fraction": bright_fraction,
            "aspect_ratio": aspect_ratio,
            "resolution_norm": resolution_norm,
            "noise_estimate": noise,
        }

    def to_vector(self, features: Dict[str, float]) -> np.ndarray:
        return np.asarray(
            [float(features.get(name, 0.0)) for name in QUALITY_FEATURE_NAMES], dtype=np.float32
        )

    @staticmethod
    def names() -> tuple[str, ...]:
        return QUALITY_FEATURE_NAMES

    def degraded(self, image: Any, degradations: List[str]) -> Dict[str, float]:
        """Compute quality features; ``degradations`` is metadata for callers.

        The controlled-degradation augmentation is applied upstream (see the
        uncertainty training config); this method simply records the plan so the
        resulting feature vector can be tagged.
        """

        features = self.compute(image)
        features["degradation_count"] = float(len(degradations))
        return features


__all__: List[str] = ["QualityFeatureExtractor", "QUALITY_FEATURE_NAMES"]
