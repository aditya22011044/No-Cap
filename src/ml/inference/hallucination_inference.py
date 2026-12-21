"""Inference wrapper for the hallucination-type classifier.

The head is multi-label over
:data:`~src.verification.taxonomy.HALLUCINATION_CATEGORIES`. Per-category
thresholds fitted on the calibration split are read from ``calibration.json``
(under the ``thresholds`` key) and applied to the sigmoid probabilities.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from src.ml.inference import BaseInference
from src.verification.taxonomy import HALLUCINATION_CATEGORIES


class HallucinationInference(BaseInference):
    """Predict which hallucination categories apply to an input."""

    model_id = "hallucination_classifier"
    task = "multi_label"
    labels = HALLUCINATION_CATEGORIES

    def thresholds(self) -> Dict[str, float]:
        """Return per-category decision thresholds (defaulting to ``0.5``)."""

        stored = self.calibration.get("thresholds") if isinstance(self.calibration, dict) else None
        if isinstance(stored, dict):
            return {label: float(stored.get(label, 0.5)) for label in self.labels}
        return {label: 0.5 for label in self.labels}

    def predict(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Return multi-hot predictions and active categories per example."""

        output = self._run(features, **kwargs)
        logits = output["logits"]
        probabilities = output.get("probabilities")
        if probabilities is None:
            from src.ml.inference import _require_torch

            probabilities = _require_torch().sigmoid(logits)
        prob_rows: List[List[float]] = probabilities.tolist()
        threshold_map = self.thresholds()
        threshold_vector = [threshold_map[label] for label in self.labels]

        predictions: List[List[int]] = []
        categories: List[List[str]] = []
        confidence: List[float] = []
        for row in prob_rows:
            binary = [1 if value >= threshold_vector[i] else 0 for i, value in enumerate(row)]
            predictions.append(binary)
            categories.append([self.labels[i] for i, flag in enumerate(binary) if flag])
            confidence.append(float(max(row)) if row else 0.0)

        return {
            "categories": categories,
            "predictions": predictions,
            "thresholds": threshold_vector,
            "confidence": confidence,
            "probabilities": prob_rows,
            "logits": logits.tolist(),
            "model_version": self.model_version,
        }


__all__ = ["HallucinationInference"]
