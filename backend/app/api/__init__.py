"""API router aggregation.

Every router declares its own relative paths; :func:`build_router` mounts them all
under the configured ``api_prefix`` (``/api`` by default), giving the endpoint
surface required by the specification.
"""

from __future__ import annotations

from fastapi import APIRouter

from backend.app.api import (
    analysis,
    annotation,
    counterfactual,
    datasets,
    evidence,
    feedback,
    generation,
    grounding,
    health,
    history,
    jobs,
    models,
    reports,
    research,
    segmentation,
    settings,
    upload,
    verification,
)

_ROUTERS = (
    health,
    models,
    upload,
    analysis,
    verification,
    generation,
    grounding,
    segmentation,
    counterfactual,
    jobs,
    datasets,
    research,
    evidence,
    annotation,
    feedback,
    history,
    reports,
    settings,
)


def build_router() -> APIRouter:
    """Return an :class:`APIRouter` including every sub-router."""

    router = APIRouter()
    for module in _ROUTERS:
        router.include_router(module.router)
    return router


__all__ = ["build_router"]
