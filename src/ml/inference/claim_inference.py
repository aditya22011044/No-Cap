"""Inference wrapper for the claim-verification model (``claim_verifier``).

Loads the fused multimodal network via :class:`~src.ml.inference.BaseInference`
and decodes a mutually exclusive 3-class factual verdict
(``SUPPORTED`` / ``CONTRADICTED`` / ``INSUFFICIENT_EVIDENCE``).
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping

from src.ml.inference import BaseInference
from src.verification.taxonomy import VERDICTS


class ClaimInference(BaseInference):
    """Predict a factual verdict for a claim given multimodal evidence."""

    model_id = "claim_verifier"
    task = "single_label"
    labels = VERDICTS

    def predict(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Return verdict labels, indices, confidence and probabilities."""

        output = self._run(features, **kwargs)
        logits = output["logits"]
        probabilities = self._calibrated_probabilities(logits)
        indices: List[int] = [int(i) for i in logits.argmax(dim=-1).tolist()]
        prob_rows: List[List[float]] = probabilities.tolist()
        return {
            "verdict": [self.labels[i] for i in indices],
            "verdict_index": indices,
            "confidence": [float(max(row)) for row in prob_rows],
            "probabilities": prob_rows,
            "logits": logits.tolist(),
            "model_version": self.model_version,
        }


__all__ = ["ClaimInference"]
