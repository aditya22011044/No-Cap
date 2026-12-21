"""Report persistence + user-facing application settings.

Two responsibilities:

* **Reports** — every analysis is written to ``artifacts/reports/<id>.json`` so
  ``GET /api/reports/{id}`` always works, and (best effort) mirrored into the
  SQLite store for history listing. A missing database never loses the report.
* **App settings** — the frontend preferences are persisted as a JSON document.

Nothing here fabricates values: absent reports raise a structured error and
missing persistence degrades to the on-disk copy.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.database.repositories import AnalysisRepository, JsonSettingsStore
from src.utils.errors import NoCapError, ValidationError
from src.utils.io import atomic_write_json, read_json
from src.utils.logging_utils import get_logger
from src.verification.report import render_report

_logger = get_logger(__name__)

_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


def _summarise(report: Dict[str, Any]) -> Dict[str, Any]:
    """Compute claim verdict counts + hallucination rate from a report dict."""

    claims: List[Dict[str, Any]] = list(report.get("claims") or [])
    total = len(claims)
    supported = sum(1 for c in claims if c.get("verdict") == "SUPPORTED")
    contradicted = sum(1 for c in claims if c.get("verdict") == "CONTRADICTED")
    insufficient = sum(1 for c in claims if c.get("verdict") == "INSUFFICIENT_EVIDENCE")
    rate = float(contradicted / total) if total else 0.0
    return {
        "total_claims": total,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "insufficient_evidence_claims": insufficient,
        "hallucination_rate": round(rate, 6),
    }


def _summary_text(summary: Any) -> Optional[str]:
    """Render a stored (structured) summary as a short display string.

    The analysis/detail endpoints expose ``summary`` as the structured object
    defined by the response schema; the history *list* endpoint reuses the field
    name for a one-line label the frontend renders as text, so the object is
    flattened here rather than leaking a dict into the list payload.
    """

    if summary is None or isinstance(summary, str):
        return summary
    if isinstance(summary, dict):
        total = summary.get("total_claims")
        if total is None:
            return None
        supported = summary.get("supported_claims", 0)
        contradicted = summary.get("contradicted_claims", 0)
        insufficient = summary.get("insufficient_evidence_claims", 0)
        return (
            f"{total} claims · {supported} supported · "
            f"{contradicted} contradicted · {insufficient} insufficient"
        )
    return str(summary)


class ReportService:
    """Persist and read analysis reports and application settings."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.paths = settings.paths
        self._store = JsonSettingsStore(self.paths.artifacts / "app_settings.json")
        self._analyses = AnalysisRepository()

    # ------------------------------------------------------------------ #
    # Report paths
    # ------------------------------------------------------------------ #
    def _report_path(self, analysis_id: str) -> Path:
        safe = _SAFE_ID.sub("_", analysis_id) or "analysis"
        directory = self.paths.reports
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{safe}.json"

    # ------------------------------------------------------------------ #
    # Reports
    # ------------------------------------------------------------------ #
    def save(self, report: Dict[str, Any], *, media_reference: Optional[str] = None) -> str:
        """Persist ``report`` to disk and (best effort) to the database."""

        analysis_id = str(report.get("analysis_id") or "")
        if not analysis_id:
            raise ValidationError("Cannot persist a report without an analysis_id.")
        payload = dict(report)
        if not payload.get("summary"):
            payload["summary"] = _summarise(payload)
        atomic_write_json(self._report_path(analysis_id), payload)
        try:
            self._analyses.upsert(analysis_id, payload, media_reference=media_reference)
        except NoCapError as exc:
            _logger.warning("Report %s not mirrored to the database: %s", analysis_id, exc.message)
        return analysis_id

    def get(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        """Return a stored report from disk or the database (or ``None``)."""

        path = self._report_path(analysis_id)
        if path.exists():
            try:
                data = read_json(path)
                return data if isinstance(data, dict) else None
            except Exception as exc:  # noqa: BLE001 - corrupt report must not crash the API
                _logger.warning("Could not read report %s: %s", path, exc)
        try:
            return self._analyses.get(analysis_id)
        except NoCapError as exc:
            _logger.warning("Database lookup for %s failed: %s", analysis_id, exc.message)
            return None

    def require(self, analysis_id: str) -> Dict[str, Any]:
        report = self.get(analysis_id)
        if report is None:
            raise ValidationError(
                f"Unknown analysis '{analysis_id}'.",
                hint="Run an analysis first; reports are stored per analysis id.",
                context={"analysis_id": analysis_id},
            )
        return report

    def history(self, *, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
        """Return the persisted analysis history.

        Prefers the database; when persistence is unavailable (missing driver or
        engine) it degrades to scanning the on-disk reports, so history always
        works. Nothing is invented — only stored reports are listed.
        """

        try:
            items = self._analyses.list(limit=limit, offset=offset)
            result = {"items": items, "total": self._analyses.count()}
        except NoCapError as exc:
            _logger.warning("Database history unavailable (%s); using on-disk reports.", exc.message)
            result = self._history_from_disk(limit=limit, offset=offset)
        for item in result["items"]:
            item["summary"] = _summary_text(item.get("summary"))
        return result

    def _history_from_disk(self, *, limit: int, offset: int) -> Dict[str, Any]:
        entries: List[Dict[str, Any]] = []
        for path in sorted(self.paths.reports.glob("*.json")):
            try:
                data = read_json(path)
            except Exception as exc:  # noqa: BLE001 - corrupt report must not crash the API
                _logger.warning("Could not read report %s: %s", path, exc)
                continue
            if not isinstance(data, dict):
                continue
            entries.append(
                {
                    "analysis_id": data.get("analysis_id") or path.stem,
                    "media_type": data.get("media_type"),
                    "status": data.get("status", "completed"),
                    "overall_verdict": data.get("overall_verdict"),
                    "created_at": data.get("created_at"),
                    "processing_time_ms": data.get("processing_time_ms"),
                    "question": data.get("question"),
                    "summary": data.get("summary"),
                }
            )
        entries.sort(key=lambda item: item.get("created_at") or "", reverse=True)
        total = len(entries)
        start = max(0, offset)
        window = entries[start : start + max(1, limit)]
        return {"items": window, "total": total}

    def render(self, analysis_id: str, fmt: str = "json") -> Any:
        """Render a stored report as ``json`` / ``markdown`` / ``html``."""

        report = self.require(analysis_id)
        return render_report(report, fmt)

    def export(self, analysis_id: str, fmt: str = "json") -> Path:
        """Write a rendered report next to the JSON copy and return its path."""

        extension = {"markdown": "md", "md": "md", "html": "html"}.get(fmt.lower(), "json")
        target = self._report_path(analysis_id).with_suffix(f".{extension}")
        from src.utils.io import atomic_write_text

        atomic_write_text(target, self.render(analysis_id, fmt))
        return target

    # ------------------------------------------------------------------ #
    # Application settings
    # ------------------------------------------------------------------ #
    def app_settings(self) -> Dict[str, Any]:
        """Return the persisted application settings (empty when unset)."""

        return self._store.all()

    def update_app_settings(self, values: Dict[str, Any]) -> Dict[str, Any]:
        """Merge and persist application settings."""

        return self._store.update(values)


__all__ = ["ReportService"]
