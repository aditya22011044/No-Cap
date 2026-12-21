"""Per-category threshold selection for multi-label heads.

Chooses one threshold per hallucination category (or a single global threshold)
by maximising F1 on a **calibration split**. The selected thresholds are stored in
the model artifact's ``calibration.json`` and used at inference time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.ml.calibration.temperature_scaling import ensure_calibration_split


def _f1(tp: float, fp: float, fn: float) -> float:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0


def default_grid() -> "np.ndarray":
    """Default threshold sweep (0.05 .. 0.95 in steps of 0.05)."""

    return np.round(np.linspace(0.05, 0.95, 19), 4)


def select_thresholds(
    scores: "np.ndarray",
    targets: "np.ndarray",
    *,
    labels: Optional[Sequence[str]] = None,
    metric: str = "f1",
    grid: Optional[Sequence[float]] = None,
    default: float = 0.5,
) -> Dict[str, Any]:
    """Return ``{category: threshold}`` maximising the chosen metric per category."""

    score = np.asarray(scores, dtype=np.float64)
    target = np.asarray(targets, dtype=np.float64)
    if score.ndim != 2 or score.shape != target.shape:
        raise ValueError("scores and targets must share shape [N, C].")
    num_labels = int(score.shape[1])
    names = list(labels) if labels is not None else [str(i) for i in range(num_labels)]
    candidates = np.asarray(grid if grid is not None else default_grid(), dtype=np.float64)

    thresholds: Dict[str, float] = {}
    best_scores: Dict[str, float] = {}
    for column in range(num_labels):
        column_scores = score[:, column]
        column_targets = target[:, column] >= 0.5
        best_threshold = float(default)
        best_value = -1.0
        for threshold in candidates:
            predicted = column_scores >= threshold
            tp = float(np.logical_and(predicted, column_targets).sum())
            fp = float(np.logical_and(predicted, ~column_targets).sum())
            fn = float(np.logical_and(~predicted, column_targets).sum())
            if metric == "accuracy":
                value = float((predicted == column_targets).mean())
            else:
                value = _f1(tp, fp, fn)
            if value > best_value:
                best_value = value
                best_threshold = float(threshold)
        name = names[column] if column < len(names) else str(column)
        thresholds[name] = best_threshold
        best_scores[name] = float(best_value)
    return {"thresholds": thresholds, "scores": best_scores, "metric": metric}


def apply_thresholds(scores: "np.ndarray", thresholds: Any) -> "np.ndarray":
    """Binarise ``scores`` using a scalar, sequence or ``{name: threshold}`` mapping."""

    matrix = np.asarray(scores, dtype=np.float64)
    num_labels = matrix.shape[1] if matrix.ndim == 2 else 1
    if isinstance(thresholds, (int, float)):
        vector = np.full((num_labels,), float(thresholds), dtype=np.float64)
    elif isinstance(thresholds, dict):
        vector = np.array([float(thresholds.get(str(i), 0.5)) for i in range(num_labels)], dtype=np.float64)
    else:
        vector = np.asarray([float(v) for v in thresholds], dtype=np.float64)
        if vector.size != num_labels:
            raise ValueError(f"Expected {num_labels} thresholds, got {vector.size}.")
    return (matrix >= vector).astype(np.int64)


def threshold_report(
    scores: "np.ndarray",
    targets: "np.ndarray",
    thresholds: Any,
    *,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Summarise macro/micro F1 achieved by ``thresholds`` on the calibration split."""

    target = np.asarray(targets, dtype=np.float64)
    predicted = apply_thresholds(scores, thresholds)
    num_labels = int(target.shape[1]) if target.ndim == 2 else 1
    names = list(labels) if labels is not None else [str(i) for i in range(num_labels)]

    f1_scores: List[float] = []
    tp_total = fp_total = fn_total = 0.0
    per_category: Dict[str, float] = {}
    for column in range(num_labels):
        predicted_col = predicted[:, column] == 1
        target_col = target[:, column] >= 0.5
        tp = float(np.logical_and(predicted_col, target_col).sum())
        fp = float(np.logical_and(predicted_col, ~target_col).sum())
        fn = float(np.logical_and(~predicted_col, target_col).sum())
        per_category[names[column]] = _f1(tp, fp, fn)
        f1_scores.append(per_category[names[column]])
        tp_total += tp
        fp_total += fp
        fn_total += fn
    return {
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "micro_f1": _f1(tp_total, fp_total, fn_total),
        "per_category": per_category,
    }


__all__ = [
    "select_thresholds",
    "apply_thresholds",
    "threshold_report",
    "default_grid",
    "ensure_calibration_split",
]
