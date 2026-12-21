"""Atomic claim extraction service (thin wrapper over :mod:`src.verification.claims`)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.verification.claims import Claim, ClaimExtractor
from src.verification.taxonomy import VERDICT_INSUFFICIENT


class ClaimService:
    """Extract atomic claims from free text or structured VLM output."""

    def __init__(self, *, use_spacy: bool = False) -> None:
        self._extractor = ClaimExtractor(use_spacy=use_spacy)

    def extract(self, text: str, *, source: str = "rule") -> List[Claim]:
        """Return the atomic claims contained in ``text``."""

        return self._extractor.extract(text or "", source=source)

    @staticmethod
    def to_out(claim: Claim) -> Dict[str, Any]:
        """Serialise a :class:`Claim` into the response schema shape."""

        return {
            "claim_id": claim.claim_id,
            "text": claim.text,
            "claim_type": claim.claim_type,
            "verdict": VERDICT_INSUFFICIENT,
            "hallucination_type": None,
            "probabilities": {},
            "evidence_ids": [],
            "corrected_claim": None,
        }


__all__ = ["ClaimService"]
