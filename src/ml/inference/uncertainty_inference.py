"""Inference wrapper for the answerability / uncertainty classifier.

Decodes the mutually exclusive answerability label space
(:data:`~src.verification.taxonomy.ANSWERABILITY_LABELS`):
``ANSWERABLE`` / ``INSUFFICIENT_EVIDENCE`` / ``AMBIGUOUS``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from src.ml.inference import BaseInference
from src.verification.taxonomy import ANSWERABILITY_LABELS


class UncertaintyInference(BaseInference):
    """Predict whether a question/claim is answerable from the evidence."""

    model_id = "uncertainty_classifier"
    task = "single_label"
    labels = ANSWERABILITY_LABELS

    def predict(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Return answerability labels, indices and probabilities."""

        output = self._run(features, **kwargs)
        logits = output["logits"]
        probabilities = self._calibrated_probabilities(logits)
        indices: List[int] = [int(i) for i in logits.argmax(dim=-1).tolist()]
        prob_rows: List[List[float]] = probabilities.tolist()
        return {
            "answerability": [self.labels[i] for i in indices],
            "answerability_index": indices,
            "confidence": [float(max(row)) for row in prob_rows],
            "probabilities": prob_rows,
            "logits": logits.tolist(),
            "model_version": self.model_version,
        }


__all__ = ["UncertaintyInference"]
