"""Node 18 — Evidence fusion."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.consensus import fuse_by_claim


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Fuse evidence per claim into verdicts + calibrated confidences."""

    results = fuse_by_claim(
        state.evidence,
        verdict_threshold=float(ctx.get("verification.default_verdict_threshold", 0.5)),
        abstain_below_confidence=float(ctx.get("verification.abstain_below_confidence", 0.45)),
        require_evidence_for_support=bool(ctx.get("verification.require_evidence_for_support", True)),
    )
    verdicts = {claim_id: result.verdict for claim_id, result in results.items()}
    for claim in state.claims:
        verdicts.setdefault(claim.claim_id, "INSUFFICIENT_EVIDENCE")

    flags = dict(state.flags)
    flags["fusion"] = {claim_id: result.model_dump() for claim_id, result in results.items()}
    return {
        "verdicts": verdicts,
        "flags": flags,
        "trace": traced(state, "evidence_fusion", claims=len(verdicts)),
    }


__all__ = ["node"]
