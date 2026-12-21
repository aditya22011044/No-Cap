"""Custom-model registry and readiness endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.app.api.deps import ServicesDep
from backend.app.schemas.models import (
    CapabilitiesResponse,
    ModelManifestOut,
    ModelReadiness,
    ModelsResponse,
    ReadinessResponse,
)

router = APIRouter(tags=["models"])


@router.get("/models", response_model=ModelsResponse)
def list_models(container: ServicesDep) -> ModelsResponse:
    """List every managed model with its enriched manifest."""

    return ModelsResponse(models=[ModelManifestOut(**item) for item in container.models.manifests()])


@router.get("/models/readiness", response_model=ReadinessResponse)
def model_readiness(container: ServicesDep) -> ReadinessResponse:
    """Report per-model readiness (declared before ``/models/{model_id}``)."""

    return ReadinessResponse(models=[ModelReadiness(**item) for item in container.models.readiness()])


@router.get("/models/capabilities", response_model=CapabilitiesResponse)
def model_capabilities(container: ServicesDep) -> CapabilitiesResponse:
    """Return the universal-engine capability matrix.

    Declared before ``/models/{model_id}`` so the literal path is not captured by
    the dynamic route. Reports each capability's availability and the model
    variants / providers backing it, plus the enriched model manifests.
    """

    return CapabilitiesResponse(**container.models.capabilities())


@router.get("/models/{model_id}", response_model=ModelManifestOut)
def get_model(model_id: str, container: ServicesDep) -> ModelManifestOut:
    """Return a single model manifest."""

    manifest = container.models.manifest(model_id)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"Unknown model '{model_id}'.")
    return ModelManifestOut(**manifest)


__all__ = ["router"]
