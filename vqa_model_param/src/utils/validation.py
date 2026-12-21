"""Small, reusable validation helpers used by adapters, schemas and tests."""

from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence, TypeVar

from src.utils.errors import ValidationError

T = TypeVar("T")

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}


def require_keys(mapping: dict[str, Any], keys: Sequence[str], *, where: str) -> None:
    missing = [k for k in keys if k not in mapping]
    if missing:
        raise ValidationError(f"Missing required keys {missing} in {where}.")


def require_non_empty(value: Optional[str], *, name: str) -> str:
    if value is None or not str(value).strip():
        raise ValidationError(f"'{name}' must be a non-empty string.")
    return str(value)


def require_one_of(value: Any, allowed: Iterable[Any], *, name: str) -> Any:
    allowed_list = list(allowed)
    if value not in allowed_list:
        raise ValidationError(f"'{name}' must be one of {allowed_list}, got {value!r}.")
    return value


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def is_image_file(name: str) -> bool:
    return _ext(name) in IMAGE_EXTENSIONS


def is_video_file(name: str) -> bool:
    return _ext(name) in VIDEO_EXTENSIONS


def _ext(name: str) -> str:
    lower = name.lower()
    dot = lower.rfind(".")
    return lower[dot:] if dot >= 0 else ""


def iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-union for two ``[x1, y1, x2, y2]`` boxes."""

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    inter_w, inter_h = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def dice(mask_a: "Any", mask_b: "Any") -> float:
    """Dice coefficient for two boolean-ish arrays/nested lists."""

    try:
        import numpy as np

        a = np.asarray(mask_a).astype(bool)
        b = np.asarray(mask_b).astype(bool)
        denom = a.sum() + b.sum()
        return float(2.0 * (a & b).sum() / denom) if denom else 0.0
    except Exception:  # pragma: no cover - numpy optional
        return 0.0
