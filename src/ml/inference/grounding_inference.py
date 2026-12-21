"""Inference wrapper for the grounding-reliability classifier.

Decodes the grounding label space
(:data:`~src.verification.taxonomy.GROUNDING_LABELS`):
``VALID_GROUNDING`` / ``INCORRECT_GROUNDING`` / ``DISTRACTOR_CONFUSION`` /
``INSUFFICIENT_EVIDENCE``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from src.ml.inference import BaseInference
from src.verification.taxonomy import GROUNDING_LABELS


class GroundingInference(BaseInference):
    """Predict the reliability of a grounding / segmentation decision."""

    model_id = "grounding_verifier"
    task = "single_label"
    labels = GROUNDING_LABELS

    def predict(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Return grounding labels, indices and probabilities."""

        output = self._run(features, **kwargs)
        logits = output["logits"]
        probabilities = self._calibrated_probabilities(logits)
        indices: List[int] = [int(i) for i in logits.argmax(dim=-1).tolist()]
        prob_rows: List[List[float]] = probabilities.tolist()
        return {
            "grounding": [self.labels[i] for i in indices],
            "grounding_index": indices,
            "confidence": [float(max(row)) for row in prob_rows],
            "probabilities": prob_rows,
            "logits": logits.tolist(),
            "model_version": self.model_version,
        }


__all__ = ["GroundingInference"]
