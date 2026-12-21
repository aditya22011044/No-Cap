"""Background job endpoints: status, cancellation and SSE event streaming."""

from __future__ import annotations

from typing import Iterator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from backend.app.api.deps import ServicesDep
from backend.app.schemas.jobs import JobStatus

router = APIRouter(tags=["jobs"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job(job_id: str, container: ServicesDep) -> JobStatus:
    """Return the current status snapshot for a job."""

    return container.jobs.require(job_id)


@router.post("/jobs/{job_id}/cancel", response_model=JobStatus)
def cancel_job(job_id: str, container: ServicesDep) -> JobStatus:
    """Request cancellation of a running job."""

    return container.jobs.cancel(job_id)


@router.get("/jobs/{job_id}/events")
def stream_job_events(job_id: str, container: ServicesDep) -> StreamingResponse:
    """Stream Server-Sent Events for a job until it reaches a terminal state."""

    # Validate up-front so an unknown job yields a structured error, not a stream.
    container.jobs.require(job_id)

    def _iterator() -> Iterator[str]:
        yield ": connected\n\n"
        for event in container.jobs.stream(job_id):
            yield f"event: {event.event}\ndata: {event.model_dump_json()}\n\n"

    return StreamingResponse(_iterator(), media_type="text/event-stream", headers=_SSE_HEADERS)


__all__ = ["router"]
