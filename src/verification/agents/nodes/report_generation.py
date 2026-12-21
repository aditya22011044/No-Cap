"""Node 22 — Report generation."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.report import ReportClaim, build_report
from src.verification.taxonomy import (
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
)

_TYPE_TO_CATEGORY = {
    "OBJECT": "OBJECT",
    "ATTRIBUTE": "ATTRIBUTE",
    "COUNT": "COUNT",
    "SPATIAL": "SPATIAL",
    "RELATIONSHIP": "RELATIONSHIP",
    "ACTION": "ACTION",
    "TEMPORAL": "TEMPORAL",
    "GENERAL_SEMANTIC": "GENERAL_SEMANTIC",
}


def _overall_verdict(verdicts: Dict[str, str]) -> Optional[str]:
    if not verdicts:
        return None
    values = list(verdicts.values())
    if any(v == VERDICT_CONTRADICTED for v in values):
        return VERDICT_CONTRADICTED
    if all(v == VERDICT_SUPPORTED for v in values):
        return VERDICT_SUPPORTED
    return VERDICT_INSUFFICIENT


def _model_versions(state: VerificationState) -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for record in state.evidence:
        if record.source_model and record.model_version:
            versions.setdefault(record.source_model, record.model_version)
    uncertainty = state.uncertainty or {}
    if uncertainty.get("method") == "uncertainty_classifier" and uncertainty.get("model_version"):
        versions.setdefault("uncertainty_classifier", str(uncertainty["model_version"]))
    hallucination_version = state.flags.get("hallucination_model_version")
    if hallucination_version:
        versions.setdefault("hallucination_classifier", str(hallucination_version))
    return versions


#: Verification node -> the dependency capability it exercises. Used to explain
#: which models were skipped and why (spec §24 / §30).
_NODE_CAPABILITY: Dict[str, str] = {
    "object_verification": "object_detector",
    "attribute_verification": "media_understanding",
    "counting": "object_detector",
    "spatial_reasoning": "object_detector",
    "relationship_verification": "scene_graph",
    "grounding": "grounding_verifier",
    "segmentation": "segmenter",
    "video_action": "video_action",
    "temporal_verification": "video_action",
    "evidence_retrieval": "retriever",
}

#: Evidence ``source_model`` -> the capability it represents (they usually match,
#: but the trained video head reports itself as ``video_verifier``).
_SOURCE_TO_CAPABILITY: Dict[str, str] = {
    "video_verifier": "video_action",
}

#: Capabilities that only apply to video media.
_VIDEO_ONLY_CAPABILITIES: tuple[str, ...] = ("video_action",)


def _models_used(state: VerificationState) -> List[str]:
    """Capabilities/models that actually produced output for this analysis."""

    used: set = set()
    for record in state.evidence:
        if record.source_model:
            used.add(_SOURCE_TO_CAPABILITY.get(record.source_model, record.source_model))
    uncertainty = state.uncertainty or {}
    if uncertainty.get("method") == "uncertainty_classifier":
        used.add("uncertainty_classifier")
    if state.flags.get("hallucination_model_version"):
        used.add("hallucination_classifier")
    return sorted(used)


def _models_skipped(state: VerificationState, deps: Any) -> List[Dict[str, str]]:
    """Candidate capabilities that did not contribute, with a short reason."""

    used = set(_models_used(state))
    skipped: List[Dict[str, str]] = []
    seen: set = set()
    routed_nodes = sorted({node for nodes in state.routing.values() for node in nodes})
    for node_name in routed_nodes:
        capability = _NODE_CAPABILITY.get(node_name)
        if not capability or capability in seen:
            continue
        seen.add(capability)
        if capability in used:
            continue
        configured = deps.get(capability) is not None if deps is not None else False
        skipped.append(
            {
                "capability": capability,
                "reason": "not configured" if not configured else "produced no evidence for these claims",
            }
        )
    if state.media_type != "video":
        for capability in _VIDEO_ONLY_CAPABILITIES:
            if capability not in seen and capability not in used:
                skipped.append({"capability": capability, "reason": "not applicable to image media"})
    return skipped


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Assemble the standard analysis report."""

    correction = state.flags.get("correction", {}) or {}
    diff = correction.get("diff", []) if isinstance(correction, dict) else []
    corrected_by_claim = {
        d.get("claim_id"): d.get("after")
        for d in diff
        if d.get("action") == "corrected" and d.get("after")
    }
    fusion = state.flags.get("fusion", {})

    report_claims: List[ReportClaim] = []
    for claim in state.claims:
        verdict = state.verdicts.get(claim.claim_id, VERDICT_INSUFFICIENT)
        probabilities = (fusion.get(claim.claim_id) or {}).get("probabilities", {}) if fusion else {}
        evidence_ids = [r.evidence_id for r in state.evidence if r.claim_id == claim.claim_id]
        hallucination_type = _TYPE_TO_CATEGORY.get(claim.claim_type) if verdict == VERDICT_CONTRADICTED else None
        report_claims.append(
            ReportClaim(
                claim_id=claim.claim_id,
                text=claim.text,
                claim_type=claim.claim_type,
                verdict=verdict,
                hallucination_type=hallucination_type,
                probabilities=probabilities,
                evidence_ids=evidence_ids,
                corrected_claim=corrected_by_claim.get(claim.claim_id),
            )
        )

    report = build_report(
        analysis_id=state.analysis_id,
        status="completed" if not state.errors else "completed_with_warnings",
        media_type=state.media_type,
        question=state.question,
        original_response=state.original_response,
        overall_verdict=_overall_verdict(state.verdicts),
        claims=report_claims,
        evidence=[record.to_dict() for record in state.evidence],
        hallucination_categories=state.hallucination_categories,
        uncertainty=state.uncertainty,
        corrected_response=state.corrected_response,
        reverification=state.reverification,
        model_versions=_model_versions(state),
        models_used=_models_used(state),
        models_skipped=_models_skipped(state, getattr(ctx, "deps", None)),
        agent_trace=list(state.trace),
        processing_time_ms=state.flags.get("processing_time_ms"),
        limitations=list(state.flags.get("limitations", [])),
    )

    flags = dict(state.flags)
    flags["report"] = report.to_dict()
    return {
        "flags": flags,
        "trace": traced(state, "report_generation", claims=len(report_claims)),
    }


__all__ = ["node"]
