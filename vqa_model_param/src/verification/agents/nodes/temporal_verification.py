"""Node 14 — Temporal verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, label_matches, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT


def _ordering_satisfied(predicate: Optional[str], first_start: float, second_start: float) -> bool:
    if not predicate:
        return False
    p = predicate.lower()
    if p in {"before", "first", "earlier"}:
        return first_start <= second_start
    if p in {"after", "then", "later", "subsequently", "afterward", "afterwards"}:
        return first_start >= second_start
    return False


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify temporal-ordering claims for video media."""

    claims = [c for c in state.claims if "temporal_verification" in state.routing.get(c.claim_id, [])]
    model = ctx.deps.video_action
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []
    frames = int(ctx.get("video.default_frames", 16))

    if claims and state.media_type != "video":
        return {"trace": traced(state, "temporal_verification", skipped=True, reason="non_video_media")}

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "temporal_verification", "tool budget exhausted")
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
            errors = record_error(state, "temporal_verification", f"Temporal verification failed: {exc}")
            continue

        first = _event_start(actions, claim.subject)
        second = _event_start(actions, claim.object)
        if first is None or second is None:
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="VIDEO_FRAME",
                    source_model="video_action",
                    payload={"subject": claim.subject, "object": claim.object, "resolved": False},
                    limitations=["Could not resolve both events in time for temporal reasoning."],
                    stance=STANCE_NEUTRAL,
                )
            )
        else:
            satisfied = _ordering_satisfied(claim.predicate, first, second)
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="VIDEO_FRAME",
                    source_model="video_action",
                    timestamps=[first, second],
                    payload={"predicate": claim.predicate, "first": first, "second": second},
                    stance=STANCE_SUPPORT if satisfied else STANCE_CONTRADICT,
                )
            )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["video_action unavailable; temporal verification degraded."])
        errors = record_error(state, "temporal_verification", "video_action unavailable", capability="video_action")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "temporal_verification", claims=len(done), unavailable=unavailable),
    }


def _event_start(actions: Any, label: Optional[str]) -> Optional[float]:
    for action in actions or []:
        if not isinstance(action, dict):
            continue
        if label_matches(action.get("label") or action.get("action"), label):
            return float(action.get("start", 0.0))
    return None


__all__ = ["node"]
