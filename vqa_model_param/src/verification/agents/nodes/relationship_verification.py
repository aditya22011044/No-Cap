"""Node 10 — Relationship verification."""

from __future__ import annotations

from typing import Any, Dict, List

from src.verification.agents.nodes import add_limitations, run_scene_graph
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify subject-predicate-object relations using the scene graph."""

    claims = [c for c in state.claims if "relationship_verification" in state.routing.get(c.claim_id, [])]
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "relationship_verification", "tool budget exhausted")
            break
        result = run_scene_graph(ctx, state, claim, node_name="relationship_verification")
        if result is None:
            unavailable = True
            continue
        evidence.extend(result)
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["scene_graph unavailable; relationship verification degraded."])
        errors = record_error(
            state, "relationship_verification", "scene_graph unavailable", capability="scene_graph"
        )
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "relationship_verification", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
