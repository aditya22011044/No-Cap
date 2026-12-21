"""Shared FastAPI dependencies and orchestration helpers for the API routers."""

from __future__ import annotations

from typing import Annotated, Any, Callable, Union

from fastapi import Depends

from backend.app.schemas.analysis import AnalysisResponse
from backend.app.schemas.jobs import JobStatus
from backend.app.services import Services, get_services
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)


def services() -> Services:
    """FastAPI dependency returning the process-wide services container."""

    return get_services()


ServicesDep = Annotated[Services, Depends(services)]


def persist_analysis(container: Services, response: AnalysisResponse) -> None:
    """Store an analysis report (never fails the request if persistence is down)."""

    try:
        container.reports.save(response.model_dump(), media_reference=response.media_reference)
    except Exception as exc:  # noqa: BLE001 - report persistence must not break the API
        _logger.warning("Could not persist analysis %s: %s", response.analysis_id, exc)


def run_analysis(
    container: Services,
    *,
    kind: str,
    background: bool,
    task: Callable[[], AnalysisResponse],
) -> Union[AnalysisResponse, JobStatus]:
    """Run an analysis inline, or schedule it as a background job.

    ``background=True`` exercises the job manager + SSE stream (``resolveAnalysis``
    on the frontend polls the returned :class:`JobStatus`); the default runs inline
    and returns the canonical :class:`AnalysisResponse`.
    """

    if background:
        def _runner(handle: Any) -> AnalysisResponse:
            handle.update(progress=0.05, stage="starting", message="Analysis started.")
            response = task()
            handle.update(progress=0.9, stage="persisting", message="Persisting report.")
            persist_analysis(container, response)
            return response

        return container.jobs.submit(kind, _runner)

    response = task()
    persist_analysis(container, response)
    return response


__all__ = ["services", "ServicesDep", "persist_analysis", "run_analysis"]
