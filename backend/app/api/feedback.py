"""Human feedback endpoint."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.database.repositories import FeedbackRepository
from backend.app.schemas.common import FeedbackPayload, OkResponse

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=OkResponse)
def submit_feedback(payload: FeedbackPayload, container: ServicesDep) -> OkResponse:
    """Persist human feedback about an analysis (or a single claim)."""

    feedback_id = FeedbackRepository().add(
        analysis_id=payload.analysis_id,
        claim_id=payload.claim_id,
        rating=payload.rating,
        comment=payload.comment,
    )
    return OkResponse(detail=feedback_id)


__all__ = ["router"]
