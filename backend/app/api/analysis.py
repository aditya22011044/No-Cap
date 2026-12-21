"""Image and video analysis endpoints.

Both endpoints run the agentic verification pipeline through
:class:`~backend.app.services.verification_service.VerificationService` and return
the canonical :class:`AnalysisResponse`. When ``?background=true`` is supplied the
work is scheduled on the in-process :class:`JobManager` and a :class:`JobStatus`
is returned instead (the frontend then polls ``/jobs/{job_id}``).
"""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep, run_analysis
from backend.app.schemas.analysis import (
    AnalysisResponse,
    ImageAnalysisRequest,
    VideoAnalysisRequest,
)
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["analysis"])


@router.post("/analysis/image", response_model=Union[AnalysisResponse, JobStatus])
def analyze_image(
    payload: ImageAnalysisRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Verify an AI response about a single image."""

    return run_analysis(
        container,
        kind="analysis.image",
        background=background,
        task=lambda: container.verification.analyze_image(
            file_id=payload.file_id,
            media_url=payload.media_url,
            question=payload.question,
            candidate_answer=payload.candidate_answer or payload.claim,
        ),
    )


@router.post("/analysis/video", response_model=Union[AnalysisResponse, JobStatus])
def analyze_video(
    payload: VideoAnalysisRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Verify an AI response about a video against temporal evidence."""

    return run_analysis(
        container,
        kind="analysis.video",
        background=background,
        task=lambda: container.verification.analyze_video(
            file_id=payload.file_id,
            media_url=payload.media_url,
            question=payload.question,
            candidate_answer=payload.candidate_answer or payload.claim,
        ),
    )


__all__ = ["router"]
