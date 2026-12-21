"""Evidence schemas mirroring :class:`src.verification.evidence.EvidenceRecord`."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import Field

from backend.app.schemas.common import BaseSchema


class EvidenceOut(BaseSchema):
    """One piece of verification evidence attached to a claim and media item."""

    evidence_id: str
    analysis_id: Optional[str] = None
    claim_id: Optional[str] = None
    media_id: Optional[str] = None
    evidence_type: str
    source_model: Optional[str] = None
    model_version: Optional[str] = None
    coordinates: Optional[List[float]] = None
    timestamps: Optional[List[float]] = None
    raw_score: Optional[float] = None
    calibrated_confidence: Optional[float] = None
    artifact_reference: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    stance: Optional[str] = None
    evidence_class: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, record: Any) -> "EvidenceOut":
        data = record.to_dict() if hasattr(record, "to_dict") else dict(record)
        return cls(
            **{
                "evidence_id": str(data.get("evidence_id", "")),
                "analysis_id": data.get("analysis_id"),
                "claim_id": data.get("claim_id"),
                "media_id": data.get("media_id"),
                "evidence_type": str(data.get("evidence_type", "")),
                "source_model": data.get("source_model"),
                "model_version": data.get("model_version"),
                "coordinates": data.get("coordinates"),
                "timestamps": data.get("timestamps"),
                "raw_score": data.get("raw_score"),
                "calibrated_confidence": data.get("calibrated_confidence"),
                "artifact_reference": data.get("artifact_reference"),
                "limitations": list(data.get("limitations") or []),
                "stance": (data.get("payload") or {}).get("stance"),
                "evidence_class": (data.get("payload") or {}).get("evidence_class"),
                "payload": data.get("payload") or {},
            }
        )


class EvidenceGraphOut(BaseSchema):
    """Frontend-friendly serialisation of the evidence graph."""

    nodes: List[Dict[str, Any]] = Field(default_factory=list)
    edges: List[Dict[str, Any]] = Field(default_factory=list)


# --------------------------------------------------------------------------- #
# Evidence index (ingestion + retrieval)
# --------------------------------------------------------------------------- #


class EvidenceRecordIn(BaseSchema):
    """A single evidence document to index for later retrieval.

    ``text`` (or ``caption`` / ``label`` / ``description``) is embedded and
    matched against subsequent claims; ``evidence_type`` drives whether a hit
    counts as direct visual or background evidence.
    """

    evidence_type: str = "RETRIEVED_DOCUMENT"
    text: Optional[str] = None
    caption: Optional[str] = None
    label: Optional[str] = None
    description: Optional[str] = None
    claim_id: Optional[str] = None
    media_id: Optional[str] = None
    analysis_id: Optional[str] = None
    coordinates: Optional[List[float]] = None
    timestamps: Optional[List[float]] = None
    source_model: Optional[str] = None
    model_version: Optional[str] = None
    raw_score: Optional[float] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class EvidenceIndexRequest(BaseSchema):
    """Index one or more evidence records, scoped to a media/analysis."""

    media_id: Optional[str] = None
    analysis_id: Optional[str] = None
    records: List[EvidenceRecordIn] = Field(default_factory=list)


class EvidenceIndexResponse(BaseSchema):
    """Result of an evidence-indexing request."""

    indexed: int = 0
    total: int = 0


class EvidenceStatsResponse(BaseSchema):
    """Current evidence-index configuration and size."""

    indexed: int = 0
    top_k: int = 8
    require_same_media: bool = True
    rerank: bool = True


class EvidenceQueryRequest(BaseSchema):
    """Ad-hoc retrieval query against the evidence index."""

    query: str
    media_id: Optional[str] = None
    analysis_id: Optional[str] = None
    top_k: Optional[int] = None


class EvidenceQueryResponse(BaseSchema):
    """Retrieval hits for an ad-hoc query."""

    hits: List[Dict[str, Any]] = Field(default_factory=list)


__all__ = [
    "EvidenceOut",
    "EvidenceGraphOut",
    "EvidenceRecordIn",
    "EvidenceIndexRequest",
    "EvidenceIndexResponse",
    "EvidenceStatsResponse",
    "EvidenceQueryRequest",
    "EvidenceQueryResponse",
]
