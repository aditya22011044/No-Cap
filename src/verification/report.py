"""Standard analysis report + JSON/Markdown/HTML rendering.

The report mirrors the canonical response schema. Unavailable values are kept as
``None``/``[]`` rather than invented.
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)


class ReportClaim(BaseModel):
    """A claim entry in the standard analysis response."""

    claim_id: str
    text: str
    claim_type: Optional[str] = None
    verdict: str
    hallucination_type: Optional[str] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    evidence_ids: List[str] = Field(default_factory=list)
    corrected_claim: Optional[str] = None


class AnalysisReport(BaseModel):
    """The standard NO-CAP AI analysis response."""

    analysis_id: str
    status: str = "completed"
    media_type: Optional[str] = None
    question: Optional[str] = None
    original_response: Optional[str] = None
    overall_verdict: Optional[str] = None
    claims: List[ReportClaim] = Field(default_factory=list)
    evidence: List[Dict[str, Any]] = Field(default_factory=list)
    hallucination_categories: List[str] = Field(default_factory=list)
    uncertainty: Optional[Dict[str, Any]] = None
    corrected_response: Optional[str] = None
    reverification: Optional[Dict[str, Any]] = None
    model_versions: Dict[str, str] = Field(default_factory=dict)
    #: Models/capabilities that actually contributed to this analysis.
    models_used: List[str] = Field(default_factory=list)
    #: Models/capabilities that were candidates but not used, with a reason.
    models_skipped: List[Dict[str, Any]] = Field(default_factory=list)
    agent_trace: List[Dict[str, Any]] = Field(default_factory=list)
    processing_time_ms: Optional[float] = None
    limitations: List[str] = Field(default_factory=list)
    summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def compute_summary(claims: Sequence[ReportClaim]) -> Dict[str, Any]:
    """Compute supported/contradicted/insufficient counts and hallucination rate."""

    total = len(claims)
    supported = sum(1 for c in claims if c.verdict == "SUPPORTED")
    contradicted = sum(1 for c in claims if c.verdict == "CONTRADICTED")
    insufficient = sum(1 for c in claims if c.verdict == "INSUFFICIENT_EVIDENCE")
    rate = float(contradicted / total) if total else 0.0
    return {
        "total_claims": total,
        "supported_claims": supported,
        "contradicted_claims": contradicted,
        "insufficient_evidence_claims": insufficient,
        "hallucination_rate": round(rate, 6),
    }


def build_report(**fields: Any) -> AnalysisReport:
    """Build an :class:`AnalysisReport`, filling the summary when omitted."""

    report = AnalysisReport(**fields)
    if report.summary is None:
        report.summary = compute_summary(report.claims)
    return report


def _render_markdown(report: AnalysisReport) -> str:
    lines: List[str] = [f"# Analysis {report.analysis_id}", ""]
    lines.append(f"- **Status:** {report.status}")
    if report.media_type:
        lines.append(f"- **Media type:** {report.media_type}")
    if report.overall_verdict:
        lines.append(f"- **Overall verdict:** {report.overall_verdict}")
    if report.question:
        lines.append(f"- **Question:** {report.question}")
    if report.original_response:
        lines.append(f"- **Original response:** {report.original_response}")
    if report.corrected_response:
        lines.append(f"- **Corrected response:** {report.corrected_response}")
    if report.summary:
        lines.append("")
        lines.append("## Summary")
        for key, value in report.summary.items():
            lines.append(f"- {key}: {value}")
    if report.claims:
        lines.append("")
        lines.append("## Claims")
        lines.append("| claim_id | verdict | type | text |")
        lines.append("| --- | --- | --- | --- |")
        for claim in report.claims:
            lines.append(
                f"| {claim.claim_id} | {claim.verdict} | {claim.claim_type or ''} | {claim.text} |"
            )
    if report.evidence:
        lines.append("")
        lines.append("## Evidence")
        for item in report.evidence:
            lines.append(f"- {item.get('evidence_id')}: {item.get('evidence_type')} ({item.get('stance', 'n/a')})")
    if report.hallucination_categories:
        lines.append("")
        lines.append(f"**Hallucination categories:** {', '.join(report.hallucination_categories)}")
    if report.limitations:
        lines.append("")
        lines.append("## Limitations")
        for item in report.limitations:
            lines.append(f"- {item}")
    return "\n".join(lines)


def _render_html(report: AnalysisReport) -> str:
    body = html.escape(_render_markdown(report))
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>Analysis {html.escape(report.analysis_id)}</title></head>"
        f"<body><pre>{body}</pre></body></html>"
    )


def render_report(report: AnalysisReport | Dict[str, Any], fmt: str = "json") -> str:
    """Render a report as ``json``, ``markdown`` or ``html``."""

    if isinstance(report, dict):
        report = AnalysisReport(**report)
    fmt = (fmt or "json").lower()
    if fmt in {"json", "json_"}:
        return json.dumps(report.to_dict(), indent=2, ensure_ascii=False, default=str)
    if fmt in {"markdown", "md"}:
        return _render_markdown(report)
    if fmt == "html":
        return _render_html(report)
    raise ValueError(f"Unsupported report format: {fmt!r} (use json | markdown | html).")


__all__ = ["ReportClaim", "AnalysisReport", "build_report", "render_report", "compute_summary"]
