"""Segmentation evidence analysis endpoint."""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep, run_analysis
from backend.app.schemas.analysis import AnalysisResponse, SegmentationRequest
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["segmentation"])


@router.post("/segmentation/analyze", response_model=Union[AnalysisResponse, JobStatus])
def analyze_segmentation(
    payload: SegmentationRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Analyse segmentation evidence for a query/claim."""

    return run_analysis(
        container,
        kind="segmentation.analyze",
        background=background,
        task=lambda: container.verification.analyze_segmentation(
            query=payload.query,
            file_id=payload.file_id,
            media_url=payload.media_url,
        ),
    )


__all__ = ["router"]
