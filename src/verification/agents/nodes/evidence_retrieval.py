"""Node 15 — Evidence retrieval."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_NEUTRAL
from src.verification.taxonomy import EVIDENCE_TYPES as _EVIDENCE_TYPES


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Retrieve supporting evidence scoped strictly to this media/analysis."""

    retriever = ctx.deps.retriever
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    flags = dict(state.flags)

    if retriever is None:
        flags["limitations"] = add_limitations(state, ["retriever unavailable; evidence retrieval skipped."])
        return {
            "flags": flags,
            "trace": traced(state, "evidence_retrieval", unavailable=True),
        }

    media_id = state.flags.get("media_id")
    # Identify the embedding backend so retrieved evidence reports a model
    # version (surfaced in the report's ``model_versions``).
    _inner = getattr(retriever, "_retriever", None)
    _embedder = getattr(_inner, "embedder", None)
    retriever_version = getattr(_embedder, "name", None) or "retriever"
    retrieved = 0
    for claim in state.claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "evidence_retrieval", "tool budget exhausted")
            break
        try:
            # Scope strictly by media: evidence is indexed against a media id and
            # may span multiple analyses, whereas ``state.analysis_id`` is a fresh
            # per-run id that would filter everything out if used as a hard scope.
            hits = retriever.retrieve(
                claim.text,
                media_id=media_id,
                claim_id=claim.claim_id,
            )
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "evidence_retrieval", f"Retrieval failed: {exc}")
            continue
        for hit in hits or []:
            evidence_type = getattr(hit, "evidence_type", None) or "RETRIEVED_DOCUMENT"
            if evidence_type not in _EVIDENCE_TYPES:
                evidence_type = "RETRIEVED_DOCUMENT"
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type=evidence_type,
                    source_model="retriever",
                    model_version=retriever_version,
                    coordinates=getattr(hit, "coordinates", None),
                    timestamps=getattr(hit, "timestamps", None),
                    raw_score=float(getattr(hit, "score", 0.0) or 0.0),
                    calibrated_confidence=None,
                    payload={
                        "text": getattr(hit, "text", ""),
                        "evidence_class": getattr(hit, "evidence_class", "background"),
                        "provenance": getattr(hit, "provenance", {}) or {},
                    },
                    limitations=list(getattr(hit, "limitations", []) or []),
                    stance=STANCE_NEUTRAL,
                )
            )
            retrieved += 1
        tool_calls += 1

    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "evidence_retrieval", retrieved=retrieved),
    }


__all__ = ["node"]
