"""Node 13 — Video action."""

from __future__ import annotations

from typing import Any, Dict, List

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, label_matches, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify action claims for video media using the video-action model."""

    claims = [c for c in state.claims if "video_action" in state.routing.get(c.claim_id, [])]
    model = ctx.deps.video_action
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []
    frames = int(ctx.get("video.default_frames", 16))

    if claims and state.media_type != "video":
        return {
            "trace": traced(state, "video_action", skipped=True, reason="non_video_media"),
        }

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "video_action", "tool budget exhausted")
            break
        if model is None:
            unavailable = True
            continue
        try:
            actions = model.actions(state.media_reference, frames=frames)
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "video_action", f"Video action failed: {exc}")
            continue
        matched = False
        for action in actions or []:
            if not isinstance(action, dict):
                continue
            label = action.get("label") or action.get("action")
            score = float(action.get("score", 0.5) or 0.5)
            is_match = label_matches(label, claim.predicate)
            matched = matched or is_match
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="VIDEO_FRAME",
                    source_model="video_action",
                    timestamps=[float(action.get("start", 0.0)), float(action.get("end", 0.0))],
                    raw_score=score,
                    calibrated_confidence=score,
                    payload={"action": label, "target": claim.predicate},
                    stance=STANCE_SUPPORT if is_match else STANCE_NEUTRAL,
                )
            )
        if claim.predicate and not matched:
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="VIDEO_FRAME",
                    source_model="video_action",
                    payload={"action": None, "target": claim.predicate, "absence": True},
                    limitations=["Action not observed; absence-based evidence is weaker."],
                    stance=STANCE_CONTRADICT,
                )
            )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["video_action unavailable; video action degraded."])
        errors = record_error(state, "video_action", "video_action unavailable", capability="video_action")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "video_action", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
