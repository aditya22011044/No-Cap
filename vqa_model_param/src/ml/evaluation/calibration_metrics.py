"""Calibration metrics.

Expected / maximum calibration error, the Brier score, negative log-likelihood
and the reliability-diagram binning used to render reliability plots. All the
functions operate on predicted probabilities and ground-truth labels and use the
*top-class confidence* (``max`` probability) for the ECE/MCE binning.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _to_arrays(probabilities: "np.ndarray", labels: Sequence[int]) -> tuple["np.ndarray", "np.ndarray"]:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.ndim == 1:
        probs = np.stack([1.0 - probs, probs], axis=1)
    target = np.asarray([int(v) for v in labels], dtype=np.int64)
    return probs, target


def expected_calibration_error(
    probabilities: "np.ndarray", labels: Sequence[int], *, n_bins: int = 15
) -> float:
    """Top-class ECE over ``n_bins`` equally spaced confidence bins."""

    probs, target = _to_arrays(probabilities, labels)
    confidence = probs.max(axis=1)
    predicted = probs.argmax(axis=1)
    correct = (predicted == target).astype(np.float64)
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    total = len(confidence)
    if total == 0:
        return 0.0
    ece = 0.0
    for index in range(len(bins) - 1):
        lower, upper = bins[index], bins[index + 1]
        mask = (confidence > lower) & (confidence <= upper)
        count = int(mask.sum())
        if count == 0:
            continue
        avg_conf = float(confidence[mask].mean())
        avg_acc = float(correct[mask].mean())
        ece += (count / total) * abs(avg_conf - avg_acc)
    return float(ece)


def maximum_calibration_error(
    probabilities: "np.ndarray", labels: Sequence[int], *, n_bins: int = 15
) -> float:
    """Largest per-bin gap between mean confidence and mean accuracy."""

    probs, target = _to_arrays(probabilities, labels)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == target).astype(np.float64)
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    worst = 0.0
    for index in range(len(bins) - 1):
        mask = (confidence > bins[index]) & (confidence <= bins[index + 1])
        if not mask.any():
            continue
        gap = abs(float(confidence[mask].mean()) - float(correct[mask].mean()))
        worst = max(worst, gap)
    return float(worst)


def brier_score(probabilities: "np.ndarray", labels: Sequence[int]) -> float:
    """Multiclass Brier score (mean squared error against the one-hot target)."""

    probs, target = _to_arrays(probabilities, labels)
    one_hot = np.zeros_like(probs)
    valid = (target >= 0) & (target < probs.shape[1])
    one_hot[valid, target[valid]] = 1.0
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def negative_log_likelihood(probabilities: "np.ndarray", labels: Sequence[int]) -> float:
    """Mean negative log-likelihood of the true class."""

    probs, target = _to_arrays(probabilities, labels)
    valid = (target >= 0) & (target < probs.shape[1])
    if not valid.any():
        return 0.0
    true_probs = probs[valid, target[valid]]
    return float(-np.mean(np.log(np.clip(true_probs, 1e-12, 1.0))))


def reliability_diagram(
    probabilities: "np.ndarray", labels: Sequence[int], *, n_bins: int = 15
) -> List[Dict[str, float]]:
    """Per-bin (confidence, accuracy, count) rows for a reliability plot."""

    probs, target = _to_arrays(probabilities, labels)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == target).astype(np.float64)
    bins = np.linspace(0.0, 1.0, max(2, int(n_bins)) + 1)
    rows: List[Dict[str, float]] = []
    for index in range(len(bins) - 1):
        mask = (confidence > bins[index]) & (confidence <= bins[index + 1])
        count = int(mask.sum())
        rows.append(
            {
                "bin_lower": float(bins[index]),
                "bin_upper": float(bins[index + 1]),
                "count": float(count),
                "confidence": float(confidence[mask].mean()) if count else 0.0,
                "accuracy": float(correct[mask].mean()) if count else 0.0,
            }
        )
    return rows


def compute_calibration_metrics(
    probabilities: "np.ndarray",
    labels: Sequence[int],
    *,
    n_bins: int = 15,
    include_diagram: bool = False,
) -> Dict[str, Any]:
    """Aggregate the calibration metrics into one report dictionary."""

    metrics: Dict[str, Any] = {
        "ece": expected_calibration_error(probabilities, labels, n_bins=n_bins),
        "mce": maximum_calibration_error(probabilities, labels, n_bins=n_bins),
        "brier": brier_score(probabilities, labels),
        "nll": negative_log_likelihood(probabilities, labels),
        "n_bins": int(n_bins),
    }
    if include_diagram:
        metrics["reliability_diagram"] = reliability_diagram(probabilities, labels, n_bins=n_bins)
    return metrics


__all__ = [
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "negative_log_likelihood",
    "reliability_diagram",
    "compute_calibration_metrics",
]
