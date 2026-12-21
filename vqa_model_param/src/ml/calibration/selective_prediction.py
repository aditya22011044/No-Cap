"""Selective prediction / abstention.

Given confidence scores, a model can abstain on low-confidence inputs. This
module provides risk-coverage analysis and a :class:`SelectivePredictor` that
picks a confidence threshold (on a **calibration split**) to hit a target risk,
then annotates predictions as answered or abstained at inference time.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from src.ml.calibration.temperature_scaling import ensure_calibration_split


def risk_coverage_curve(
    confidences: "np.ndarray", correct: "np.ndarray", *, n_points: int = 50
) -> List[Dict[str, float]]:
    """Return ``[{coverage, risk, threshold}]`` sweeping from high to low confidence."""

    confidence = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    if confidence.shape != hits.shape or confidence.size == 0:
        return []
    thresholds = np.linspace(float(confidence.max()), float(confidence.min()), max(2, int(n_points)))
    rows: List[Dict[str, float]] = []
    total = confidence.size
    for threshold in thresholds:
        keep = confidence >= threshold
        coverage = float(keep.sum() / total)
        risk = float(1.0 - hits[keep].mean()) if keep.any() else 0.0
        rows.append({"coverage": coverage, "risk": risk, "threshold": float(threshold)})
    return rows


def selective_risk(confidences: "np.ndarray", correct: "np.ndarray", threshold: float) -> float:
    """Error rate among the samples that survive the confidence threshold."""

    confidence = np.asarray(confidences, dtype=np.float64)
    hits = np.asarray(correct, dtype=np.float64)
    keep = confidence >= float(threshold)
    if not keep.any():
        return 0.0
    return float(1.0 - hits[keep].mean())


class SelectivePredictor:
    """Confidence-thresholded abstention wrapper."""

    def __init__(self, threshold: float = 0.5, *, split: Any = None) -> None:
        self.threshold = float(threshold)
        self.split = ensure_calibration_split(split)

    # ------------------------------------------------------------------ #
    def fit(
        self,
        confidences: "np.ndarray",
        correct: "np.ndarray",
        *,
        target_risk: float = 0.1,
    ) -> "SelectivePredictor":
        """Pick the lowest threshold whose retained risk is ``<= target_risk``."""

        curve = risk_coverage_curve(confidences, correct)
        feasible = [row for row in curve if row["risk"] <= float(target_risk)]
        if feasible:
            # Maximise coverage (lowest threshold) while staying under target risk.
            self.threshold = float(max(feasible, key=lambda row: row["coverage"])["threshold"])
        elif curve:
            self.threshold = float(min(curve, key=lambda row: row["risk"])["threshold"])
        return self

    def predict(self, probabilities: "np.ndarray") -> Dict[str, Any]:
        """Return predictions plus abstention flags from class probabilities."""

        probs = np.asarray(probabilities, dtype=np.float64)
        if probs.ndim == 1:
            probs = np.stack([1.0 - probs, probs], axis=1)
        confidence = probs.max(axis=1)
        predicted = probs.argmax(axis=1)
        answered = confidence >= self.threshold
        return {
            "predicted_index": [int(v) for v in predicted],
            "confidence": [float(v) for v in confidence],
            "answered": [bool(v) for v in answered],
            "abstained": [bool(not v) for v in answered],
            "threshold": self.threshold,
        }

    def coverage(self, probabilities: "np.ndarray") -> float:
        result = self.predict(probabilities)
        answered = result["answered"]
        return float(sum(answered) / len(answered)) if answered else 0.0

    # ------------------------------------------------------------------ #
    def state_dict(self) -> Dict[str, Any]:
        return {"method": "selective", "threshold": self.threshold, "split": self.split}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        if state:
            self.threshold = float(state.get("threshold", self.threshold))
            self.split = state.get("split", self.split)


def risk_coverage_summary(
    confidences: "np.ndarray", correct: "np.ndarray", *, target_risk: float = 0.1
) -> Dict[str, Any]:
    """Fit a predictor to ``target_risk`` and summarise the achievable coverage."""

    predictor = SelectivePredictor().fit(confidences, correct, target_risk=target_risk)
    confidence = np.asarray(confidences, dtype=np.float64)
    answered = confidence >= predictor.threshold
    return {
        "threshold": predictor.threshold,
        "target_risk": float(target_risk),
        "coverage": float(answered.mean()) if answered.size else 0.0,
        "selective_risk": selective_risk(confidences, correct, predictor.threshold),
    }


__all__ = [
    "SelectivePredictor",
    "risk_coverage_curve",
    "risk_coverage_summary",
    "selective_risk",
    "ensure_calibration_split",
]
