"""Counterfactual consistency analysis endpoint."""

from __future__ import annotations

from typing import Union

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep, run_analysis
from backend.app.schemas.analysis import AnalysisResponse, CounterfactualRequest
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["counterfactual"])


@router.post("/counterfactual/analyze", response_model=Union[AnalysisResponse, JobStatus])
def analyze_counterfactual(
    payload: CounterfactualRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Run counterfactual consistency analysis for a response."""

    return run_analysis(
        container,
        kind="counterfactual.analyze",
        background=background,
        task=lambda: container.verification.analyze_counterfactual(
            query=payload.query,
            original_file_id=payload.original_file_id,
            original_url=payload.original_url,
            counterfactual_file_id=payload.counterfactual_file_id,
            counterfactual_url=payload.counterfactual_url,
        ),
    )


__all__ = ["router"]
