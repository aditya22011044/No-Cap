"""Grounding & segmentation evaluation metrics.

Box geometry (IoU), mask overlap (Dice), and best-match box accuracy used to
evaluate the grounding / segmentation reliability model. Ground-truth geometry is
available *only* at evaluation time and is never fed to the model.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.ml.evaluation.classification_metrics import compute_classification_metrics


def box_iou(box: Sequence[float], boxes: "np.ndarray") -> "np.ndarray":
    """IoU of one ``[x1, y1, x2, y2]`` box against an ``[N, 4]`` box array."""

    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float64)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_box = max(0.0, (box[2] - box[0])) * max(0.0, (box[3] - box[1]))
    area_boxes = np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(
        boxes[:, 3] - boxes[:, 1], 0.0, None
    )
    union = area_box + area_boxes - inter
    return np.where(union > 0, inter / union, 0.0)


def mean_iou(pred_boxes: "np.ndarray", gt_boxes: "np.ndarray") -> float:
    """Greedy best-match mean IoU between predicted and ground-truth boxes."""

    pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if pred.size == 0 or gt.size == 0:
        return 0.0
    ious: List[float] = []
    for box in pred:
        ious.append(float(box_iou(box, gt).max()))
    return float(np.mean(ious)) if ious else 0.0


def box_accuracy(
    pred_boxes: "np.ndarray", gt_boxes: "np.ndarray", *, iou_threshold: float = 0.5
) -> float:
    """Fraction of predicted boxes that match a ground-truth box above ``iou_threshold``."""

    pred = np.asarray(pred_boxes, dtype=np.float64).reshape(-1, 4)
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if pred.size == 0:
        return 0.0
    if gt.size == 0:
        return 0.0
    hits = sum(1 for box in pred if float(box_iou(box, gt).max()) >= float(iou_threshold))
    return float(hits / pred.shape[0])


def dice(mask_a: "np.ndarray", mask_b: "np.ndarray") -> float:
    """Dice/F1 overlap between two binary masks."""

    a = np.asarray(mask_a).astype(bool)
    b = np.asarray(mask_b).astype(bool)
    if a.shape != b.shape:
        return 0.0
    denom = a.sum() + b.sum()
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a, b).sum() / denom)


def compute_grounding_metrics(
    labels_true: Sequence[int],
    labels_pred: Sequence[int],
    *,
    num_classes: Optional[int] = None,
    labels: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Classification metrics over the grounding-reliability label space."""

    return compute_classification_metrics(
        labels_true, labels_pred, num_classes=num_classes, labels=labels
    )


__all__ = [
    "box_iou",
    "mean_iou",
    "box_accuracy",
    "dice",
    "compute_grounding_metrics",
]
