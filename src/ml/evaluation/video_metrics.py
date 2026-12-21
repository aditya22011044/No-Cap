"""Video claim-verification metrics.

Combines the standard 3-class verdict metrics with a temporal-stability measure
(fraction of per-frame predictions agreeing with the clip-level majority), which
is useful for diagnosing flickering predictions on longer clips.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.ml.evaluation.classification_metrics import compute_classification_metrics


def temporal_stability(frame_predictions: Sequence[Sequence[int]]) -> float:
    """Mean fraction of per-frame predictions that agree with the clip majority.

    ``frame_predictions`` is a sequence of per-sample label sequences.
    """

    scores = []
    for preds in frame_predictions:
        values = [int(v) for v in preds]
        if not values:
            continue
        unique, counts = np.unique(values, return_counts=True)
        scores.append(float(counts.max() / len(values)))
    return float(np.mean(scores)) if scores else 0.0


def compute_video_metrics(
    labels_true: Sequence[int],
    labels_pred: Sequence[int],
    *,
    num_classes: Optional[int] = None,
    labels: Optional[Sequence[str]] = None,
    frame_predictions: Optional[Sequence[Sequence[int]]] = None,
) -> Dict[str, Any]:
    """Verdict metrics plus optional temporal stability."""

    metrics = compute_classification_metrics(
        labels_true, labels_pred, num_classes=num_classes, labels=labels
    )
    if frame_predictions is not None:
        metrics["temporal_stability"] = temporal_stability(frame_predictions)
    return metrics


__all__ = ["temporal_stability", "compute_video_metrics"]
