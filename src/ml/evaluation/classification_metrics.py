"""Single-label (multi-class) classification metrics.

Pure NumPy implementations (no scikit-learn dependency) so the metrics are
usable anywhere in the pipeline — training validation, benchmarking and the
research notebooks — and produce JSON-serialisable dictionaries.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def confusion_matrix(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> "np.ndarray":
    """Return a ``num_classes x num_classes`` int confusion matrix."""

    size = max(1, int(num_classes))
    matrix = np.zeros((size, size), dtype=np.int64)
    for true, pred in zip(y_true, y_pred):
        t, p = int(true), int(pred)
        if 0 <= t < size and 0 <= p < size:
            matrix[t, p] += 1
    return matrix


def _prf(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def per_class_metrics(
    y_true: Sequence[int], y_pred: Sequence[int], num_classes: int
) -> List[Dict[str, float]]:
    """Precision / recall / F1 / support for every class."""

    matrix = confusion_matrix(y_true, y_pred, num_classes)
    results: List[Dict[str, float]] = []
    for i in range(matrix.shape[0]):
        tp = float(matrix[i, i])
        fp = float(matrix[:, i].sum() - tp)
        fn = float(matrix[i, :].sum() - tp)
        precision, recall, f1 = _prf(tp, fp, fn)
        results.append(
            {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": float(tp + fn),
            }
        )
    return results


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    *,
    num_classes: Optional[int] = None,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compute accuracy, macro/weighted precision-recall-F1 and per-class scores."""

    true = [int(v) for v in y_true]
    pred = [int(v) for v in y_pred]
    if num_classes is None:
        num_classes = (max(true + pred) + 1) if (true or pred) else 1
    size = max(1, int(num_classes))

    per_class = per_class_metrics(true, pred, size)
    supports = np.array([c["support"] for c in per_class], dtype=np.float64)
    total_support = float(supports.sum())
    support_denominator = total_support if total_support > 0 else 1.0

    macro_f1 = float(np.mean([c["f1"] for c in per_class])) if per_class else 0.0
    macro_precision = float(np.mean([c["precision"] for c in per_class])) if per_class else 0.0
    macro_recall = float(np.mean([c["recall"] for c in per_class])) if per_class else 0.0
    weighted_f1 = float(sum(c["f1"] * c["support"] for c in per_class) / support_denominator)

    matrix = confusion_matrix(true, pred, size)
    correct = float(np.trace(matrix))
    accuracy = float(correct / total_support) if total_support > 0 else 0.0

    names = list(labels) if labels is not None else [str(i) for i in range(size)]
    per_class_named = {names[i] if i < len(names) else str(i): per_class[i] for i in range(size)}

    return {
        "num_samples": int(total_support),
        "num_classes": size,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "weighted_f1": weighted_f1,
        "per_class": per_class_named,
        "confusion_matrix": matrix.tolist(),
    }


__all__ = [
    "confusion_matrix",
    "per_class_metrics",
    "compute_classification_metrics",
]
