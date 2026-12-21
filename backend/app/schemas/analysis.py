"""Analysis request/response schemas.

:class:`AnalysisResponse` mirrors the canonical standard analysis response with
**exactly** the required keys. It is built from the internal
:class:`~src.verification.report.AnalysisReport`; unavailable values are passed
through as ``None`` / ``[]`` and are never invented.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field

from backend.app.schemas.claims import ClaimOut
from backend.app.schemas.common import BaseSchema, VerificationSettings


class AnalysisResponse(BaseSchema):
    """The standard NO-CAP AI analysis response (exact key contract)."""

    analysis_id: str
    status: str = "completed"
    media_type: Optional[str] = None
    question: Optional[str] = None
    original_response: Optional[str] = None
    overall_verdict: Optional[str] = None
    claims: List[ClaimOut] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    hallucination_categories: List[str] = Field(default_factory=list)
    summary: Optional[Dict[str, Any]] = None
    uncertainty: Optional[Dict[str, Any]] = None
    corrected_response: Optional[str] = None
    reverification: Optional[Dict[str, Any]] = None
    model_versions: Dict[str, str] = Field(default_factory=dict)
    models_used: List[str] = Field(default_factory=list)
    models_skipped: List[Dict[str, Any]] = Field(default_factory=list)
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)
    processing_time_ms: Optional[float] = None
    limitations: List[str] = Field(default_factory=list)

    # ---- Presentational extras (frontend tolerates; never fabricated) ------
    media_reference: Optional[str] = None
    media_url: Optional[str] = None
    error: Optional[str] = None
    created_at: Optional[str] = None

    @classmethod
    def from_report(cls, report: Any) -> "AnalysisResponse":
        """Build the response from an :class:`AnalysisReport` (or its ``dict``)."""

        data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
        claims = [
            ClaimOut(
                claim_id=str(claim.get("claim_id", "")),
                text=str(claim.get("text", "")),
                claim_type=claim.get("claim_type"),
                verdict=str(claim.get("verdict", "INSUFFICIENT_EVIDENCE")),
                hallucination_type=claim.get("hallucination_type"),
                probabilities=claim.get("probabilities") or {},
                evidence_ids=list(claim.get("evidence_ids") or []),
                corrected_claim=claim.get("corrected_claim"),
            )
            for claim in data.get("claims", []) or []
        ]
        return cls(
            analysis_id=str(data.get("analysis_id", "")),
            status=str(data.get("status", "completed")),
            media_type=data.get("media_type"),
            question=data.get("question"),
            original_response=data.get("original_response"),
            overall_verdict=data.get("overall_verdict"),
            claims=claims,
            evidence=list(data.get("evidence") or []),
            hallucination_categories=list(data.get("hallucination_categories") or []),
            summary=data.get("summary"),
            uncertainty=data.get("uncertainty"),
            corrected_response=data.get("corrected_response"),
            reverification=data.get("reverification"),
            model_versions=dict(data.get("model_versions") or {}),
            models_used=list(data.get("models_used") or []),
            models_skipped=list(data.get("models_skipped") or []),
            agent_trace=list(data.get("agent_trace") or []),
            processing_time_ms=data.get("processing_time_ms"),
            limitations=list(data.get("limitations") or []),
        )


# --------------------------------------------------------------------------- #
# Requests
# --------------------------------------------------------------------------- #


class ImageAnalysisRequest(BaseSchema):
    file_id: Optional[str] = None
    media_url: Optional[str] = None
    question: Optional[str] = None
    candidate_answer: Optional[str] = None
    claim: Optional[str] = None
    settings: Optional[VerificationSettings] = None


class VideoAnalysisRequest(ImageAnalysisRequest):
    frames: Optional[int] = None
    adaptive_sampling: Optional[bool] = None
    caption: Optional[str] = None


class ClaimVerificationRequest(BaseSchema):
    claim: str
    media_url: Optional[str] = None
    file_id: Optional[str] = None
    context: Optional[str] = None
    settings: Optional[VerificationSettings] = None


class GroundingRequest(BaseSchema):
    query: str
    file_id: Optional[str] = None
    media_url: Optional[str] = None
    box_threshold: Optional[float] = None
    text_threshold: Optional[float] = None


class SegmentationRequest(BaseSchema):
    query: Optional[str] = None
    file_id: Optional[str] = None
    media_url: Optional[str] = None
    max_masks: Optional[int] = None
    min_mask_area_ratio: Optional[float] = None


class CounterfactualRequest(BaseSchema):
    query: str
    original_file_id: Optional[str] = None
    counterfactual_file_id: Optional[str] = None
    original_url: Optional[str] = None
    counterfactual_url: Optional[str] = None
    original_category: Optional[str] = None
    replacement_category: Optional[str] = None


class GenerationRequest(BaseSchema):
    file_id: Optional[str] = None
    media_url: Optional[str] = None
    question: Optional[str] = None
    original_response: Optional[str] = None
    candidate_answer: Optional[str] = None
    settings: Optional[VerificationSettings] = None


__all__ = [
    "ClaimOut",
    "AnalysisResponse",
    "ImageAnalysisRequest",
    "VideoAnalysisRequest",
    "ClaimVerificationRequest",
    "GroundingRequest",
    "SegmentationRequest",
    "CounterfactualRequest",
    "GenerationRequest",
]
