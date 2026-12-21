"""Multi-label metrics (e.g. hallucination categories).

Operates on sigmoid scores and turns them into binary predictions using a scalar
or per-category threshold vector. Reports macro / micro precision-recall-F1,
per-category scores and subset (exact-match) accuracy.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

Thresholds = Union[float, Sequence[float], Dict[str, float]]


def resolve_thresholds(thresholds: Thresholds, num_labels: int, labels: Optional[Sequence[str]] = None) -> "np.ndarray":
    """Broadcast ``thresholds`` to a ``num_labels`` vector."""

    if isinstance(thresholds, (int, float)):
        return np.full((int(num_labels),), float(thresholds), dtype=np.float64)
    if isinstance(thresholds, dict):
        names = list(labels) if labels is not None else [str(i) for i in range(num_labels)]
        return np.array([float(thresholds.get(name, 0.5)) for name in names], dtype=np.float64)
    values = np.asarray([float(v) for v in thresholds], dtype=np.float64)
    if values.size != num_labels:
        raise ValueError(f"Expected {num_labels} thresholds, got {values.size}.")
    return values


def apply_thresholds(scores: "np.ndarray", thresholds: "np.ndarray") -> "np.ndarray":
    """Binarise ``scores`` (``[N, C]``) with a broadcastable ``thresholds`` vector."""

    matrix = np.asarray(scores, dtype=np.float64)
    thresh = np.asarray(thresholds, dtype=np.float64)
    return (matrix >= thresh).astype(np.int64)


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def per_category_metrics(
    targets: "np.ndarray", predictions: "np.ndarray"
) -> List[Dict[str, float]]:
    """Precision / recall / F1 / support for every category column."""

    target = np.asarray(targets)
    pred = np.asarray(predictions)
    results: List[Dict[str, float]] = []
    for c in range(target.shape[1]):
        tp = float(((pred[:, c] == 1) & (target[:, c] == 1)).sum())
        fp = float(((pred[:, c] == 1) & (target[:, c] == 0)).sum())
        fn = float(((pred[:, c] == 0) & (target[:, c] == 1)).sum())
        precision, recall, f1 = _prf(tp, fp, fn)
        results.append(
            {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
        )
    return results


def compute_multilabel_metrics(
    targets: "np.ndarray",
    scores: "np.ndarray",
    *,
    thresholds: Thresholds = 0.5,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute macro/micro metrics and subset accuracy for multi-label output."""

    target = np.asarray(targets, dtype=np.float64)
    score = np.asarray(scores, dtype=np.float64)
    if target.ndim != 2 or score.shape != target.shape:
        raise ValueError("targets and scores must share shape [N, C].")
    num_labels = int(target.shape[1])
    threshold_vector = resolve_thresholds(thresholds, num_labels, labels)
    pred = apply_thresholds(score, threshold_vector)

    per_category = per_category_metrics(target, pred)
    macro_f1 = float(np.mean([c["f1"] for c in per_category])) if per_category else 0.0
    macro_precision = float(np.mean([c["precision"] for c in per_category])) if per_category else 0.0
    macro_recall = float(np.mean([c["recall"] for c in per_category])) if per_category else 0.0

    tp_micro = float(((pred == 1) & (target == 1)).sum())
    fp_micro = float(((pred == 1) & (target == 0)).sum())
    fn_micro = float(((pred == 0) & (target == 1)).sum())
    micro_precision, micro_recall, micro_f1 = _prf(tp_micro, fp_micro, fn_micro)

    subset_accuracy = float((pred == target).all(axis=1).mean()) if target.shape[0] else 0.0

    names = list(labels) if labels is not None else [str(i) for i in range(num_labels)]
    per_category_named = {names[i]: per_category[i] for i in range(num_labels)}

    return {
        "num_samples": int(target.shape[0]),
        "num_labels": num_labels,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "micro_f1": micro_f1,
        "micro_precision": micro_precision,
        "micro_recall": micro_recall,
        "subset_accuracy": subset_accuracy,
        "thresholds": threshold_vector.tolist(),
        "per_category": per_category_named,
    }


__all__ = [
    "resolve_thresholds",
    "apply_thresholds",
    "per_category_metrics",
    "compute_multilabel_metrics",
]
