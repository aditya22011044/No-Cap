"""Shared/common schemas: errors, health, uploads, settings, history, annotation.

All schemas are lenient (``extra="ignore"``) so the backend tolerates the
frontend sending additional presentation fields.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class BaseSchema(BaseModel):
    """Base schema with lenient parsing and UTF-8 safe serialisation."""

    model_config = ConfigDict(extra="ignore")


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #


class ErrorResponse(BaseSchema):
    """Structured error envelope returned for every failed request."""

    error: str
    message: str
    hint: Optional[str] = None
    context: Dict[str, Any] = Field(default_factory=dict)


class OkResponse(BaseSchema):
    """Generic success acknowledgement."""

    ok: bool = True
    detail: Optional[str] = None


# --------------------------------------------------------------------------- #
# Health
# --------------------------------------------------------------------------- #


class HealthResponse(BaseSchema):
    status: str = "ok"
    version: Optional[str] = None
    uptime_seconds: Optional[float] = None
    models_loaded: Optional[int] = None
    database: Optional[str] = None
    message: Optional[str] = None


class GpuDevice(BaseSchema):
    index: int
    name: str
    memory_total_mb: Optional[float] = None
    memory_used_mb: Optional[float] = None
    utilization: Optional[float] = None


class GpuHealth(BaseSchema):
    available: bool = False
    device_count: Optional[int] = None
    devices: List[GpuDevice] = Field(default_factory=list)
    cuda_version: Optional[str] = None
    message: Optional[str] = None


# --------------------------------------------------------------------------- #
# Uploads
# --------------------------------------------------------------------------- #


class UploadResponse(BaseSchema):
    file_id: str
    filename: Optional[str] = None
    url: Optional[str] = None
    media_type: Optional[str] = None
    size_bytes: Optional[int] = None


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


class AnnotationPreferences(BaseSchema):
    auto_advance: Optional[bool] = None
    require_notes: Optional[bool] = None
    default_task: Optional[str] = None


class AppSettings(BaseSchema):
    """User-facing application settings (persisted to a JSON file)."""

    backend_base_url: Optional[str] = None
    theme: Optional[Literal["dark", "light"]] = None
    verdict_threshold: Optional[float] = None
    abstain_below_confidence: Optional[float] = None
    hallucination_thresholds: Optional[Dict[str, float]] = None
    annotation_preferences: Optional[AnnotationPreferences] = None


class VerificationSettings(BaseSchema):
    """Per-request verification overrides."""

    verdict_threshold: Optional[float] = None
    abstain_below_confidence: Optional[float] = None
    require_evidence_for_support: Optional[bool] = None
    use_calibrated_probabilities: Optional[bool] = None
    enable_proactive_mode: Optional[bool] = None


# --------------------------------------------------------------------------- #
# History
# --------------------------------------------------------------------------- #


class HistoryItem(BaseSchema):
    analysis_id: str
    media_type: Optional[str] = None
    status: str = "completed"
    overall_verdict: Optional[str] = None
    created_at: Optional[str] = None
    processing_time_ms: Optional[float] = None
    question: Optional[str] = None
    summary: Optional[Any] = None


class HistoryResponse(BaseSchema):
    items: List[HistoryItem] = Field(default_factory=list)
    total: int = 0


# --------------------------------------------------------------------------- #
# Annotation
# --------------------------------------------------------------------------- #

AnnotationTaskType = Literal[
    "claim_verification",
    "label_correction",
    "grounding_validation",
    "segmentation_validation",
    "temporal_annotation",
    "counterfactual_review",
    "ambiguous",
]


class TemporalSegmentSchema(BaseSchema):
    start: float
    end: float
    description: Optional[str] = None
    entities: Optional[List[str]] = None
    order: Optional[int] = None
    verified: Optional[bool] = None


class AnnotationItem(BaseSchema):
    item_id: str
    task_type: AnnotationTaskType
    media_type: Optional[str] = None
    media_url: Optional[str] = None
    question: Optional[str] = None
    claim_text: Optional[str] = None
    model_verdict: Optional[str] = None
    model_confidence: Optional[float] = None
    candidate_verdict: Optional[str] = None
    boxes: Optional[List[Dict[str, Any]]] = None
    masks: Optional[List[Dict[str, Any]]] = None
    reference_labels: Optional[List[str]] = None
    segments: Optional[List[TemporalSegmentSchema]] = None
    pair: Optional[Dict[str, Any]] = None
    status: Optional[str] = None
    priority: Optional[int] = None
    notes: Optional[str] = None


class AnnotationQueueResponse(BaseSchema):
    items: List[AnnotationItem] = Field(default_factory=list)


class AnnotationReviewPayload(BaseSchema):
    item_id: str
    task_type: AnnotationTaskType
    verdict: Optional[str] = None
    corrected_label: Optional[str] = None
    accepted: Optional[bool] = None
    notes: Optional[str] = None
    reviewed_by: Optional[str] = None


class TemporalAnnotationPayload(BaseSchema):
    item_id: str
    segments: List[TemporalSegmentSchema] = Field(default_factory=list)
    verified: bool = False
    notes: Optional[str] = None
    reviewed_by: Optional[str] = None


class AnnotationResult(BaseSchema):
    ok: bool = True
    item_id: Optional[str] = None
    annotation_id: Optional[str] = None


# --------------------------------------------------------------------------- #
# Feedback
# --------------------------------------------------------------------------- #


class FeedbackPayload(BaseSchema):
    analysis_id: str
    claim_id: Optional[str] = None
    rating: Optional[Literal["correct", "incorrect", "uncertain"]] = None
    comment: Optional[str] = None


__all__ = [
    "BaseSchema",
    "ErrorResponse",
    "OkResponse",
    "HealthResponse",
    "GpuDevice",
    "GpuHealth",
    "UploadResponse",
    "AppSettings",
    "AnnotationPreferences",
    "VerificationSettings",
    "HistoryItem",
    "HistoryResponse",
    "AnnotationTaskType",
    "TemporalSegmentSchema",
    "AnnotationItem",
    "AnnotationQueueResponse",
    "AnnotationReviewPayload",
    "TemporalAnnotationPayload",
    "AnnotationResult",
    "FeedbackPayload",
]
