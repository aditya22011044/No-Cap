"""Service layer for the NO-CAP AI backend.

The backend is a *modular monolith*: a small set of long-lived services share a
single :class:`Services` container attached to the FastAPI application state.
Services never train models; they orchestrate the reusable ``src`` packages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from backend.app.config import Settings, get_settings

if TYPE_CHECKING:  # pragma: no cover - typing only
    from backend.app.services.claim_service import ClaimService
    from backend.app.services.correction_service import CorrectionService
    from backend.app.services.evidence_service import EvidenceService
    from backend.app.services.job_manager import JobManager
    from backend.app.services.media_service import MediaService
    from backend.app.services.model_service import ModelService
    from backend.app.services.report_service import ReportService
    from backend.app.services.retrieval_service import RetrievalService
    from backend.app.services.verification_service import VerificationService


@dataclass
class Services:
    """The composition root consumed by the API routers."""

    settings: Settings
    media: "MediaService"
    models: "ModelService"
    claims: "ClaimService"
    evidence: "EvidenceService"
    retrieval: "RetrievalService"
    verification: "VerificationService"
    correction: "CorrectionService"
    jobs: "JobManager"
    reports: "ReportService"


_services: Optional[Services] = None


def build_services(settings: Optional[Settings] = None) -> Services:
    """Construct the full service graph (imports are performed lazily)."""

    settings = settings or get_settings()

    from backend.app.services.claim_service import ClaimService
    from backend.app.services.correction_service import CorrectionService
    from backend.app.services.evidence_service import EvidenceService
    from backend.app.services.job_manager import JobManager
    from backend.app.services.media_service import MediaService
    from backend.app.services.model_service import ModelService
    from backend.app.services.report_service import ReportService
    from backend.app.services.retrieval_service import RetrievalService
    from backend.app.services.verification_service import VerificationService

    media = MediaService(settings)
    retrieval = RetrievalService(settings)
    models = ModelService(settings, retriever=retrieval)
    claims = ClaimService()
    evidence = EvidenceService()
    verification = VerificationService(models=models, media=media, settings=settings)
    correction = CorrectionService()
    reports = ReportService(settings)
    jobs = JobManager(settings)

    return Services(
        settings=settings,
        media=media,
        models=models,
        claims=claims,
        evidence=evidence,
        retrieval=retrieval,
        verification=verification,
        correction=correction,
        jobs=jobs,
        reports=reports,
    )


def init_services(settings: Optional[Settings] = None) -> Services:
    """Build and cache the services container."""

    global _services
    _services = build_services(settings)
    return _services


def get_services() -> Services:
    """Return the cached services container (building it on first access)."""

    global _services
    if _services is None:
        _services = build_services()
    return _services


def reset_services() -> None:
    """Drop the cached container (used by tests)."""

    global _services
    _services = None


__all__ = ["Services", "build_services", "init_services", "get_services", "reset_services"]
