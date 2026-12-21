"""Node 5 — Claim routing."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.routing import build_routing
from src.verification.agents.state import VerificationContext, VerificationState, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Route each claim to the tools relevant to its ``claim_type``."""

    routing = build_routing(state.claims, media_type=state.media_type)
    return {
        "routing": routing,
        "trace": traced(state, "claim_routing", routed=int(sum(len(v) for v in routing.values()))),
    }


__all__ = ["node"]
