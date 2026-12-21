"""Data-access repositories for the backend store.

Repositories import ORM entities lazily inside their methods, so importing this
module never requires ``sqlalchemy``. The :class:`JsonSettingsStore` has no
database dependency at all and always works (settings persist to a JSON file).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.database.connection import require_sqlalchemy
from src.utils.io import atomic_write_json, read_json
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)


class AnalysisRepository:
    """Persist and query analysis reports."""

    def upsert(self, analysis_id: str, report: Dict[str, Any], *, media_reference: Optional[str] = None) -> None:
        require_sqlalchemy()
        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        summary = report.get("summary") or {}
        with session_scope() as session:
            row = session.get(entities.Analysis, analysis_id)
            if row is None:
                row = entities.Analysis(analysis_id=analysis_id)
                session.add(row)
            row.media_type = report.get("media_type")
            row.status = report.get("status", "completed")
            row.question = report.get("question")
            row.overall_verdict = report.get("overall_verdict")
            row.processing_time_ms = report.get("processing_time_ms")
            row.summary = summary.get("hallucination_rate") if isinstance(summary, dict) else None
            row.media_reference = media_reference
            row.report = report

    def get(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        require_sqlalchemy()
        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            row = session.get(entities.Analysis, analysis_id)
            return dict(row.report) if row is not None and row.report else None

    def list(self, *, limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
        require_sqlalchemy()
        from sqlalchemy import select

        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            stmt = (
                select(entities.Analysis)
                .order_by(entities.Analysis.created_at.desc())
                .limit(max(1, limit))
                .offset(max(0, offset))
            )
            rows = session.execute(stmt).scalars().all()
            return [_history_item(row) for row in rows]

    def count(self) -> int:
        require_sqlalchemy()
        from sqlalchemy import func, select

        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            return int(session.execute(select(func.count()).select_from(entities.Analysis)).scalar_one())


class JobRepository:
    """Durable snapshot of job metadata (live state lives in JobManager)."""

    def upsert(self, payload: Dict[str, Any]) -> None:
        require_sqlalchemy()
        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            row = session.get(entities.Job, payload["job_id"])
            if row is None:
                row = entities.Job(job_id=payload["job_id"])
                session.add(row)
            for key in ("kind", "status", "progress", "stage", "message", "analysis_id", "error"):
                if key in payload:
                    setattr(row, key, payload[key])


class FeedbackRepository:
    """Store human feedback records."""

    def add(
        self,
        *,
        analysis_id: str,
        claim_id: Optional[str] = None,
        rating: Optional[str] = None,
        comment: Optional[str] = None,
    ) -> str:
        require_sqlalchemy()
        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        feedback_id = "fb_" + uuid.uuid4().hex[:16]
        with session_scope() as session:
            session.add(
                entities.Feedback(
                    feedback_id=feedback_id,
                    analysis_id=analysis_id,
                    claim_id=claim_id,
                    rating=rating,
                    comment=comment,
                )
            )
        return feedback_id

    def for_analysis(self, analysis_id: str) -> List[Dict[str, Any]]:
        require_sqlalchemy()
        from sqlalchemy import select

        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            stmt = select(entities.Feedback).where(entities.Feedback.analysis_id == analysis_id)
            rows = session.execute(stmt).scalars().all()
            return [
                {
                    "feedback_id": row.feedback_id,
                    "claim_id": row.claim_id,
                    "rating": row.rating,
                    "comment": row.comment,
                }
                for row in rows
            ]


class AnnotationRepository:
    """Store annotation reviews (queue membership is derived from model output)."""

    def add(
        self,
        *,
        item_id: str,
        task_type: str,
        verdict: Optional[str] = None,
        corrected_label: Optional[str] = None,
        accepted: Optional[bool] = None,
        notes: Optional[str] = None,
        reviewed_by: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> str:
        require_sqlalchemy()
        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        annotation_id = "ann_" + uuid.uuid4().hex[:16]
        with session_scope() as session:
            session.add(
                entities.Annotation(
                    annotation_id=annotation_id,
                    item_id=item_id,
                    task_type=task_type,
                    verdict=verdict,
                    corrected_label=corrected_label,
                    accepted=accepted,
                    notes=notes,
                    reviewed_by=reviewed_by,
                    payload=payload,
                )
            )
        return annotation_id

    def reviewed_item_ids(self) -> List[str]:
        require_sqlalchemy()
        from sqlalchemy import select

        from backend.app.database import entities
        from backend.app.database.connection import session_scope

        with session_scope() as session:
            stmt = select(entities.Annotation.item_id)
            return [str(item) for item in session.execute(stmt).scalars().all()]


def _history_item(row: Any) -> Dict[str, Any]:
    report = row.report or {}
    return {
        "analysis_id": row.analysis_id,
        "media_type": row.media_type,
        "status": row.status,
        "overall_verdict": row.overall_verdict,
        "created_at": row.created_at.isoformat() if row.created_at else None,
        "processing_time_ms": row.processing_time_ms,
        "question": row.question,
        "summary": report.get("summary"),
    }


class JsonSettingsStore:
    """File-backed key/value settings store (no database required)."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def all(self) -> Dict[str, Any]:
        if not self.path.exists():
            return {}
        try:
            data = read_json(self.path)
        except Exception as exc:  # noqa: BLE001 - corrupt settings must not crash the API
            _logger.warning("Could not read settings file %s: %s", self.path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def update(self, values: Dict[str, Any]) -> Dict[str, Any]:
        merged = self.all()
        merged.update({k: v for k, v in values.items() if v is not None})
        atomic_write_json(self.path, merged)
        return merged


__all__ = [
    "AnalysisRepository",
    "JobRepository",
    "FeedbackRepository",
    "AnnotationRepository",
    "JsonSettingsStore",
]
