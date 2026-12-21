"""Background job and SSE event schemas."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional

from backend.app.schemas.analysis import AnalysisResponse
from backend.app.schemas.common import BaseSchema

JobState = Literal["queued", "running", "completed", "failed", "cancelled"]


class JobStatus(BaseSchema):
    """Current status of a background job."""

    job_id: str
    kind: Optional[str] = None
    status: JobState = "queued"
    progress: Optional[float] = None
    stage: Optional[str] = None
    message: Optional[str] = None
    result: Optional[AnalysisResponse] = None
    error: Optional[Dict[str, Any]] = None
    created_at: Optional[str] = None
    updated_at: Optional[str] = None


class JobEvent(BaseSchema):
    """A single Server-Sent Event emitted for a job."""

    job_id: str
    event: str
    progress: Optional[float] = None
    stage: Optional[str] = None
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None
    timestamp: Optional[str] = None


__all__ = ["JobState", "JobStatus", "JobEvent"]
