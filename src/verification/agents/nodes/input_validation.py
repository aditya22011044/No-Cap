"""Node 1 — Input validation."""

from __future__ import annotations

from typing import Any, Dict

from src.utils.io import stable_hash
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Validate the request input and initialise runtime flags."""

    flags = dict(state.flags)
    problems: list[str] = []
    if not state.media_reference:
        problems.append("missing_media_reference")
    if state.media_type not in {"image", "video"}:
        problems.append("invalid_media_type")
    if not state.original_response and not state.candidate_answer:
        problems.append("missing_response")

    if not flags.get("media_id") and state.media_reference:
        flags["media_id"] = "media_" + stable_hash(state.media_reference)[:12]
    flags.setdefault("limitations", [])
    flags["valid"] = not problems
    flags["input_problems"] = problems
    max_calls = int(ctx.get("runtime.max_tool_calls", state.max_tool_calls) or state.max_tool_calls)

    update: Dict[str, Any] = {
        "flags": flags,
        "max_tool_calls": max_calls,
        "trace": traced(state, "input_validation", valid=not problems),
    }
    if problems:
        update["errors"] = record_error(state, "input_validation", "; ".join(problems))
    return update
