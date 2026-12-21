"""Application settings endpoints (frontend preferences)."""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.schemas.common import AppSettings

router = APIRouter(tags=["settings"])


@router.get("/settings", response_model=AppSettings)
def read_settings(container: ServicesDep) -> AppSettings:
    """Return the persisted application settings."""

    return AppSettings(**container.reports.app_settings())


@router.put("/settings", response_model=AppSettings)
def update_settings(payload: AppSettings, container: ServicesDep) -> AppSettings:
    """Merge and persist application settings."""

    values = payload.model_dump(exclude_none=True)
    updated = container.reports.update_app_settings(values)
    return AppSettings(**updated)


__all__ = ["router"]
