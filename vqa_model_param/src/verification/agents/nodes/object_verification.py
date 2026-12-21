"""Node 6 — Object verification."""

from __future__ import annotations

from typing import Any, Dict, List

from src.verification.agents.nodes import add_limitations, run_detection
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify object-existence claims using the object detector."""

    claims = [c for c in state.claims if "object_verification" in state.routing.get(c.claim_id, [])]
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "object_verification", "tool budget exhausted")
            break
        target = claim.target_object or claim.object or claim.subject
        result = run_detection(ctx, state, claim, node_name="object_verification", target=target)
        if result is None:
            unavailable = True
            continue
        evidence.extend(result)
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["object_detector unavailable; object verification degraded."])
        errors = record_error(state, "object_verification", "object_detector unavailable", capability="object_detector")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "object_verification", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
