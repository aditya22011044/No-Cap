"""Custom (non-foundation) model architectures.

Each architecture is a PyTorch ``nn.Module`` that can be built directly from a
:class:`~src.ml.features.feature_schema.FeatureSchema`, reports a stable
``architecture_version`` and serialises its construction config for manifests.

``ARCHITECTURES`` maps ``model_id`` -> class; :func:`get_architecture` resolves a
single model by id.
"""

from __future__ import annotations

from typing import Dict, Type

from src.ml.architectures.claim_verifier import MultimodalClaimVerificationNetwork
from src.ml.architectures.grounding_verifier import GroundingReliabilityClassifier
from src.ml.architectures.hallucination_classifier import HallucinationTypeClassifier
from src.ml.architectures.uncertainty_classifier import UncertaintyClassifier
from src.ml.architectures.video_verifier import VideoClaimVerificationNetwork
from src.utils.errors import ConfigurationError

#: Registry of ``model_id`` -> architecture class.
ARCHITECTURES: Dict[str, Type] = {
    "claim_verifier": MultimodalClaimVerificationNetwork,
    "hallucination_classifier": HallucinationTypeClassifier,
    "uncertainty_classifier": UncertaintyClassifier,
    "grounding_verifier": GroundingReliabilityClassifier,
    "video_verifier": VideoClaimVerificationNetwork,
}


def get_architecture(model_id: str) -> Type:
    """Return the architecture class registered for ``model_id``."""

    try:
        return ARCHITECTURES[model_id]
    except KeyError as exc:
        raise ConfigurationError(
            f"Unknown model_id '{model_id}'. Known architectures: {sorted(ARCHITECTURES)}.",
            hint="Register the architecture in src/ml/architectures/__init__.py.",
        ) from exc


__all__ = [
    "ARCHITECTURES",
    "get_architecture",
    "MultimodalClaimVerificationNetwork",
    "HallucinationTypeClassifier",
    "UncertaintyClassifier",
    "GroundingReliabilityClassifier",
    "VideoClaimVerificationNetwork",
]
