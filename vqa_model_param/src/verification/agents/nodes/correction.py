"""Node 20 — Correction (autonomous self-correction)."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.correction import CorrectionAgent


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Apply evidence-grounded corrections to the original response."""

    max_loops = int(ctx.get("runtime.max_correction_loops", 2))
    agent = CorrectionAgent(max_loops=max_loops)
    result = agent.correct(
        state.original_response or "",
        state.claims,
        state.verdicts,
        state.evidence,
    )
    flags = dict(state.flags)
    flags["correction"] = result.model_dump()
    return {
        "corrected_response": result.corrected_response,
        "reverification": result.reverification,
        "flags": flags,
        "trace": traced(state, "correction", changed=result.changed, loops=result.loops),
    }


__all__ = ["node"]
