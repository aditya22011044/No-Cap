"""Inference wrapper for the video claim-verification model (``video_verifier``).

The temporal network consumes a padded sequence of frame embeddings plus
optional ``timestamps`` / ``attention_mask`` side inputs and predicts a 3-class
factual verdict. Missing ``attention_mask`` is treated as fully valid, and the
model itself guarantees at least one valid frame.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

from src.ml.inference import BaseInference
from src.verification.taxonomy import VERDICTS


class VideoInference(BaseInference):
    """Predict a factual verdict for a claim across a video."""

    model_id = "video_verifier"
    task = "single_label"
    labels = VERDICTS

    def predict(
        self,
        features: Mapping[str, Any],
        *,
        timestamps: Optional[Any] = None,
        attention_mask: Optional[Any] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Return verdict labels, indices, confidence and probabilities.

        ``timestamps`` / ``attention_mask`` may be passed explicitly or embedded
        in ``features``; explicit values take precedence.
        """

        input_features: Dict[str, Any] = dict(features)
        if timestamps is None:
            timestamps = input_features.pop("timestamps", None)
        if attention_mask is None:
            attention_mask = input_features.pop("attention_mask", None)

        output = self._run(
            input_features,
            timestamps=timestamps,
            attention_mask=attention_mask,
            **kwargs,
        )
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


__all__ = ["VideoInference"]
