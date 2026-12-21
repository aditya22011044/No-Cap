"""Node 4 — Atomic claim extraction."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.nodes import add_limitations
from src.verification.agents.state import VerificationContext, VerificationState, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Extract atomic claims from the original response (or candidate answer)."""

    text = state.original_response or state.candidate_answer or ""
    claims = ctx.claim_extractor.extract_from_text(text) if text else []

    flags = dict(state.flags)
    if not claims:
        flags["limitations"] = add_limitations(state, ["No atomic claims could be extracted."])
    return {
        "claims": claims,
        "flags": flags,
        "trace": traced(state, "claim_extraction", num_claims=len(claims)),
    }


__all__ = ["node"]
