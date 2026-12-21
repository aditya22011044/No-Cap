"""Single-claim verification endpoint."""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep, run_analysis
from backend.app.schemas.analysis import AnalysisResponse, ClaimVerificationRequest
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["verification"])


@router.post("/verification/claim", response_model=Union[AnalysisResponse, JobStatus])
def verify_claim(
    payload: ClaimVerificationRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Verify a single textual claim against a media item."""

    return run_analysis(
        container,
        kind="verification.claim",
        background=background,
        task=lambda: container.verification.verify_claim(
            claim=payload.claim,
            file_id=payload.file_id,
            media_url=payload.media_url,
            question=payload.context,
        ),
    )


__all__ = ["router"]
