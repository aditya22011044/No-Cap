"""Report retrieval / rendering endpoint."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query
from fastapi.responses import PlainTextResponse

from backend.app.api.deps import ServicesDep

router = APIRouter(tags=["reports"])


@router.get("/reports/{analysis_id}")
def get_report(
    analysis_id: str,
    container: ServicesDep,
    format: str = Query("json", description="json | markdown | html"),
) -> Any:
    """Return a stored analysis report (JSON by default, or a rendered view)."""

    fmt = (format or "json").lower()
    if fmt in {"json", "json_"}:
        return container.reports.require(analysis_id)
    text = container.reports.render(analysis_id, fmt)
    media_type = "text/html" if fmt == "html" else "text/markdown"
    return PlainTextResponse(text, media_type=media_type)


__all__ = ["router"]
