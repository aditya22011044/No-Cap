"""Analysis history endpoints."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from backend.app.api.deps import ServicesDep
from backend.app.schemas.common import HistoryItem, HistoryResponse

router = APIRouter(tags=["history"])


@router.get("/history", response_model=HistoryResponse)
def history(
    container: ServicesDep,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
) -> HistoryResponse:
    """List persisted analyses (newest first) with a total count."""

    data = container.reports.history(limit=limit, offset=offset)
    return HistoryResponse(
        items=[HistoryItem(**item) for item in data["items"]],
        total=int(data["total"]),
    )


@router.get("/history/{analysis_id}")
def history_detail(analysis_id: str, container: ServicesDep) -> Any:
    """Return the full stored report for ``analysis_id``."""

    return container.reports.require(analysis_id)


__all__ = ["router"]
