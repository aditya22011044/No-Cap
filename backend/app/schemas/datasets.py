"""Dataset inventory / audit / remote-status schemas."""

from __future__ import annotations

from typing import List, Optional

from pydantic import Field

from backend.app.schemas.common import BaseSchema


class DatasetStatus(BaseSchema):
    """Availability and provenance of a single dataset."""

    name: str
    access: Optional[str] = None
    source: Optional[str] = None
    role: Optional[str] = None
    version: Optional[str] = None
    available: Optional[bool] = None
    audit_status: Optional[str] = None
    media_count: Optional[int] = None
    annotation_count: Optional[int] = None
    validated_sample_count: Optional[int] = None
    missing_files: Optional[int] = None
    corrupted_files: Optional[int] = None
    duplicate_media: Optional[int] = None
    streaming_compatible: Optional[bool] = None
    network_status: Optional[str] = None
    cache_usage_gb: Optional[float] = None
    tasks: Optional[List[str]] = None
    usage: Optional[List[str]] = None
    notes: Optional[str] = None
    error: Optional[str] = None


class DatasetsResponse(BaseSchema):
    datasets: List[DatasetStatus] = Field(default_factory=list)


class RemoteDatasetStatus(BaseSchema):
    dataset: str
    reachable: Optional[bool] = None
    latency_ms: Optional[float] = None
    message: Optional[str] = None
    checked_at: Optional[str] = None


class RemoteStatusResponse(BaseSchema):
    datasets: List[RemoteDatasetStatus] = Field(default_factory=list)


__all__ = ["DatasetStatus", "DatasetsResponse", "RemoteDatasetStatus", "RemoteStatusResponse"]
