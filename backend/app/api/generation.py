"""Reactive / proactive generation-mode endpoints.

Both modes verify an existing AI response against the media. Reactive mode returns
the standard verification report; proactive mode additionally surfaces the
evidence-grounded correction. Neither mode fabricates mode-specific models — they
reuse the same verification pipeline. A mode that is disabled in settings raises a
structured validation error.
"""

from __future__ import annotations

from typing import Callable, Union

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep, run_analysis
from backend.app.schemas.analysis import AnalysisResponse, GenerationRequest
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["generation"])


def _run(
    container: ServicesDep,
    payload: GenerationRequest,
    background: bool,
    method: Callable[..., AnalysisResponse],
) -> Union[AnalysisResponse, JobStatus]:
    return run_analysis(
        container,
        kind=f"generation.{method.__name__}",
        background=background,
        task=lambda: method(
            file_id=payload.file_id,
            media_url=payload.media_url,
            question=payload.question,
            original_response=payload.original_response,
            candidate_answer=payload.candidate_answer,
        ),
    )


@router.post("/generation/reactive", response_model=Union[AnalysisResponse, JobStatus])
def generate_reactive(
    payload: GenerationRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Reactive mode: verify an existing AI response against the media."""

    return _run(container, payload, background, container.verification.generate_reactive)


@router.post("/generation/proactive", response_model=Union[AnalysisResponse, JobStatus])
def generate_proactive(
    payload: GenerationRequest,
    container: ServicesDep,
    background: bool = Query(False, description="Run asynchronously and return a job id."),
) -> Union[AnalysisResponse, JobStatus]:
    """Proactive mode: verify and surface the evidence-grounded correction."""

    return _run(container, payload, background, container.verification.generate_proactive)


__all__ = ["router"]
