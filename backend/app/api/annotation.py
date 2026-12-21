"""Annotation queue + review endpoints.

The queue is *derived* from stored analyses (claims without a SUPPORTED verdict
and not yet reviewed); nothing is fabricated. Reviews are persisted to the
database, which requires the persistence dependency.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Optional, Set

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep
from backend.app.database.repositories import AnnotationRepository
from backend.app.schemas.common import (
    AnnotationItem,
    AnnotationQueueResponse,
    AnnotationResult,
    AnnotationReviewPayload,
    TemporalAnnotationPayload,
)
from src.utils.errors import NoCapError
from src.utils.io import read_json
from src.utils.logging_utils import get_logger

router = APIRouter(tags=["annotation"])

_logger = get_logger(__name__)


def _iter_reports(container: ServicesDep) -> Iterator[Dict[str, Any]]:
    directory = container.settings.paths.reports
    if not directory.exists():
        return
    for path in sorted(directory.glob("*.json")):
        try:
            data = read_json(path)
        except Exception as exc:  # noqa: BLE001 - skip unreadable reports
            _logger.warning("Skipping unreadable report %s: %s", path, exc)
            continue
        if isinstance(data, dict) and data.get("analysis_id"):
            yield data


def _reviewed_ids() -> Set[str]:
    try:
        return set(AnnotationRepository().reviewed_item_ids())
    except NoCapError as exc:
        _logger.warning("Annotation review lookup unavailable: %s", exc.message)
        return set()


def _confidence(claim: Dict[str, Any]) -> Optional[float]:
    probabilities = claim.get("probabilities") or {}
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    try:
        return float(max(float(value) for value in probabilities.values()))
    except (TypeError, ValueError):
        return None


def _queue(container: ServicesDep, task: Optional[str]) -> List[AnnotationItem]:
    reviewed = _reviewed_ids()
    items: List[AnnotationItem] = []
    for report in _iter_reports(container):
        media_url = report.get("media_url")
        for claim in report.get("claims") or []:
            verdict = claim.get("verdict")
            if verdict == "SUPPORTED":
                continue
            item_id = f"{report['analysis_id']}::{claim.get('claim_id')}"
            if item_id in reviewed:
                continue
            if task and task != "claim_verification":
                continue
            items.append(
                AnnotationItem(
                    item_id=item_id,
                    task_type="claim_verification",
                    media_type=report.get("media_type"),
                    media_url=media_url,
                    question=report.get("question"),
                    claim_text=claim.get("text"),
                    model_verdict=verdict,
                    model_confidence=_confidence(claim),
                    status="pending",
                )
            )
    return items


@router.get("/annotation/queue", response_model=AnnotationQueueResponse)
def annotation_queue(
    container: ServicesDep,
    task: Optional[str] = Query(None, description="Filter the queue by annotation task type."),
) -> AnnotationQueueResponse:
    """Return unreviewed claims awaiting human annotation."""

    return AnnotationQueueResponse(items=_queue(container, task))


@router.post("/annotation/review", response_model=AnnotationResult)
def submit_review(payload: AnnotationReviewPayload, container: ServicesDep) -> AnnotationResult:
    """Persist a human review for a verification item."""

    annotation_id = AnnotationRepository().add(
        item_id=payload.item_id,
        task_type=payload.task_type,
        verdict=payload.verdict,
        corrected_label=payload.corrected_label,
        accepted=payload.accepted,
        notes=payload.notes,
        reviewed_by=payload.reviewed_by,
        payload=payload.model_dump(),
    )
    return AnnotationResult(ok=True, item_id=payload.item_id, annotation_id=annotation_id)


@router.post("/annotation/temporal", response_model=AnnotationResult)
def submit_temporal(payload: TemporalAnnotationPayload, container: ServicesDep) -> AnnotationResult:
    """Persist a temporal annotation (video segments) for an item."""

    annotation_id = AnnotationRepository().add(
        item_id=payload.item_id,
        task_type="temporal_annotation",
        accepted=payload.verified,
        notes=payload.notes,
        reviewed_by=payload.reviewed_by,
        payload=payload.model_dump(),
    )
    return AnnotationResult(ok=True, item_id=payload.item_id, annotation_id=annotation_id)


__all__ = ["router"]
