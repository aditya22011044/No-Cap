"""Model registry / readiness schemas (mirror :class:`ModelManifest`)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field

from backend.app.schemas.common import BaseSchema


class ModelManifestOut(BaseSchema):
    """A model manifest enriched with presentation/readiness hints."""

    model_id: str
    model_version: str = "0.1.0"
    architecture: Optional[str] = None
    artifact_location: Optional[str] = None
    state: str = "NOT_PREPARED"
    training_config: Optional[Dict[str, Any]] = None
    dataset_version: Optional[str] = None
    dataset_fingerprint: Optional[str] = None
    feature_schema: Optional[Dict[str, Any]] = None
    feature_schema_hash: Optional[str] = None
    split_manifest_hash: Optional[str] = None
    validation_metrics: Optional[Dict[str, float]] = None
    calibration_status: Optional[str] = None
    foundation_model_dependencies: Optional[List[str]] = None
    file_checksum: Optional[str] = None
    training_timestamp: Optional[str] = None
    last_completed_epoch: Optional[int] = None
    global_training_step: Optional[int] = None
    compatibility: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # Presentation / readiness enrichment (never fabricated).
    purpose: Optional[str] = None
    training_status: Optional[str] = None
    readiness: Optional[str] = None
    loaded_device: Optional[str] = None
    artifact_size_bytes: Optional[int] = None


class ModelsResponse(BaseSchema):
    models: List[ModelManifestOut] = Field(default_factory=list)


class ModelReadiness(BaseSchema):
    model_id: str
    ready: bool = False
    state: str = "NOT_PREPARED"
    detail: Optional[str] = None
    missing_dependencies: List[str] = Field(default_factory=list)


class ReadinessResponse(BaseSchema):
    models: List[ModelReadiness] = Field(default_factory=list)


class CapabilityOut(BaseSchema):
    """A single universal-engine capability and the providers that satisfy it."""

    capability: str
    available: bool = False
    purpose: Optional[str] = None
    provided_by: List[str] = Field(default_factory=list)
    missing_dependencies: List[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseSchema):
    """Capability matrix: what the engine can do and which models back each capability."""

    capabilities: List[CapabilityOut] = Field(default_factory=list)
    models: List[ModelManifestOut] = Field(default_factory=list)


__all__ = [
    "ModelManifestOut",
    "ModelsResponse",
    "ModelReadiness",
    "ReadinessResponse",
    "CapabilityOut",
    "CapabilitiesResponse",
]
