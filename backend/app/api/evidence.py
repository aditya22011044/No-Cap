"""Evidence index endpoints (ingestion + scoped retrieval).

Operators index verifiable evidence so the verification graph can retrieve
supporting documents for each claim. Indexing is strictly scoped by ``media_id``
(and optionally ``analysis_id``) — a record is only returned for the *same*
media, so unrelated documents can never be presented as proof. Ground-truth
answer fields are dropped by the store and are never indexed.
"""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.schemas.common import OkResponse
from backend.app.schemas.evidence import (
    EvidenceIndexRequest,
    EvidenceIndexResponse,
    EvidenceQueryRequest,
    EvidenceQueryResponse,
    EvidenceStatsResponse,
)

router = APIRouter(tags=["evidence"])


def _hit_to_dict(hit: Any) -> Dict[str, Any]:
    """Serialise a retrieval hit without inventing any fields."""

    return {
        "evidence_id": str(getattr(hit, "evidence_id", "")),
        "text": getattr(hit, "text", ""),
        "evidence_type": getattr(hit, "evidence_type", None),
        "score": getattr(hit, "score", 0.0),
        "evidence_class": getattr(hit, "evidence_class", "background"),
        "media_id": getattr(hit, "media_id", None),
        "analysis_id": getattr(hit, "analysis_id", None),
        "claim_id": getattr(hit, "claim_id", None),
        "coordinates": getattr(hit, "coordinates", None),
        "timestamps": getattr(hit, "timestamps", None),
        "provenance": dict(getattr(hit, "provenance", {}) or {}),
        "limitations": list(getattr(hit, "limitations", []) or []),
    }


@router.post("/evidence", response_model=EvidenceIndexResponse)
def index_evidence(payload: EvidenceIndexRequest, container: ServicesDep) -> EvidenceIndexResponse:
    """Index evidence records scoped to a media item (and/or analysis)."""

    records: List[Dict[str, Any]] = [
        record.model_dump(exclude_none=True) for record in payload.records
    ]
    indexed = container.retrieval.index(
        records, media_id=payload.media_id, analysis_id=payload.analysis_id
    )
    return EvidenceIndexResponse(indexed=indexed, total=container.retrieval.count())


@router.get("/evidence", response_model=EvidenceStatsResponse)
def evidence_stats(container: ServicesDep) -> EvidenceStatsResponse:
    """Return the current evidence-index size and retrieval configuration."""

    retrieval = container.retrieval
    return EvidenceStatsResponse(
        indexed=retrieval.count(),
        top_k=retrieval.top_k,
        require_same_media=retrieval.require_same_media,
        rerank=retrieval.rerank,
    )


@router.post("/evidence/query", response_model=EvidenceQueryResponse)
def query_evidence(payload: EvidenceQueryRequest, container: ServicesDep) -> EvidenceQueryResponse:
    """Run an ad-hoc retrieval query against the evidence index."""

    hits = container.retrieval.retrieve(
        payload.query,
        media_id=payload.media_id,
        analysis_id=payload.analysis_id,
        top_k=payload.top_k,
    )
    return EvidenceQueryResponse(hits=[_hit_to_dict(hit) for hit in hits])


@router.delete("/evidence", response_model=OkResponse)
def clear_evidence(container: ServicesDep) -> OkResponse:
    """Drop every indexed evidence record (used to reset the index)."""

    container.retrieval.reset()
    return OkResponse(detail="Evidence index cleared.")


__all__ = ["router"]
