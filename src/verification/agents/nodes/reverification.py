"""Node 21 — Re-verification of the corrected response."""

from __future__ import annotations

from typing import Any, Dict, List

from src.verification.agents.state import VerificationContext, VerificationState, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Structurally re-verify that corrections removed/added only allowed content."""

    corrected = state.corrected_response or state.original_response or ""
    re_claims = ctx.claim_extractor.extract_from_text(corrected) if corrected else []

    correction = state.flags.get("correction", {}) or {}
    diff = correction.get("diff", []) if isinstance(correction, dict) else []
    removed: List[str] = [d.get("before") for d in diff if d.get("action") == "removed" and d.get("before")]
    corrected_texts: List[str] = [d.get("after") for d in diff if d.get("action") == "corrected" and d.get("after")]

    leaked = [sentence for sentence in removed if sentence in corrected]
    missing = [sentence for sentence in corrected_texts if sentence not in corrected]

    reverification: Dict[str, Any] = {
        "status": "reverified",
        "method": "structural_recheck",
        "passes": not leaked and not missing,
        "claims_after": len(re_claims),
        "leaked_removed_claims": leaked,
        "missing_corrections": missing,
        "previous": state.reverification,
    }
    return {
        "reverification": reverification,
        "trace": traced(state, "reverification", passes=reverification["passes"]),
    }


__all__ = ["node"]
