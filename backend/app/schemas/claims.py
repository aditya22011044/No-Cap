"""Claim schemas shared by analysis and annotation responses."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import Field

from backend.app.schemas.common import BaseSchema


class ClaimOut(BaseSchema):
    """A single atomic claim with its factual verdict and supporting evidence."""

    claim_id: str
    text: str
    claim_type: Optional[str] = None
    verdict: str = "INSUFFICIENT_EVIDENCE"
    hallucination_type: Optional[str] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    evidence_ids: List[str] = Field(default_factory=list)
    corrected_claim: Optional[str] = None


class ClaimExtractionRequest(BaseSchema):
    """Request body for extracting atomic claims from free text."""

    text: str
    source: str = "rule"


class ClaimExtractionResponse(BaseSchema):
    """Extracted atomic claims."""

    claims: List[ClaimOut] = Field(default_factory=list)


__all__ = ["ClaimOut", "ClaimExtractionRequest", "ClaimExtractionResponse"]
