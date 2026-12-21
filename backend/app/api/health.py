"""Health and GPU diagnostics endpoints."""

from __future__ import annotations

import time

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.database.connection import SQLALCHEMY_AVAILABLE, is_initialised
from backend.app.schemas.common import GpuHealth, HealthResponse

router = APIRouter(tags=["health"])

_STARTED_AT = time.monotonic()


def _database_status() -> str:
    if not SQLALCHEMY_AVAILABLE:
        return "dependency_missing"
    return "ok" if is_initialised() else "not_initialised"


@router.get("/health", response_model=HealthResponse)
def health(container: ServicesDep) -> HealthResponse:
    """Liveness/readiness probe with model + database status."""

    return HealthResponse(
        status="ok",
        version=container.settings.version,
        uptime_seconds=round(time.monotonic() - _STARTED_AT, 3),
        models_loaded=container.models.loaded_count(),
        database=_database_status(),
    )


@router.get("/health/gpu", response_model=GpuHealth)
def gpu_health(container: ServicesDep) -> GpuHealth:
    """Report CUDA/GPU availability and per-device memory (degrades gracefully)."""

    return GpuHealth(**container.models.gpu_health())


__all__ = ["router"]
