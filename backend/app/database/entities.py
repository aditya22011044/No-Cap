"""SQLAlchemy 2 ORM entities for the backend store.

Only imported when persistence is actually used (see
:mod:`backend.app.database.connection`), so ``sqlalchemy`` stays an optional
dependency for import/startup. Analysis reports are stored both as indexed
columns (for history listing) and as a JSON payload (the full standard report).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

from sqlalchemy import JSON, Boolean, DateTime, Float, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all backend tables."""


class Analysis(Base):
    """A persisted analysis run and its standard report."""

    __tablename__ = "analyses"

    analysis_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    media_type: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="completed")
    question: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    overall_verdict: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    processing_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    media_reference: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    report: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Job(Base):
    """Durable snapshot of a background job (the live state lives in JobManager)."""

    __tablename__ = "jobs"

    job_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(48), default="unknown")
    status: Mapped[str] = mapped_column(String(16), default="queued")
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    analysis_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    error: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Feedback(Base):
    """Human feedback about an analysis or a single claim."""

    __tablename__ = "feedback"

    feedback_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    analysis_id: Mapped[str] = mapped_column(String(128), index=True)
    claim_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    rating: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    comment: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Annotation(Base):
    """A human annotation / review of a verification item."""

    __tablename__ = "annotations"

    annotation_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    item_id: Mapped[str] = mapped_column(String(128), index=True)
    task_type: Mapped[str] = mapped_column(String(48), default="claim_verification")
    verdict: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    corrected_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    accepted: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    reviewed_by: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    payload: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)


class Setting(Base):
    """Key/value application settings persisted across restarts."""

    __tablename__ = "settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow)


__all__ = ["Base", "Analysis", "Job", "Feedback", "Annotation", "Setting"]
