"""Node 14 — Temporal verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.features import build_video_features
from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT
from src.verification.taxonomy import VERDICT_CONTRADICTED, VERDICT_SUPPORTED


def _stance_for_verdict(verdict: Optional[str]) -> str:
    if verdict == VERDICT_SUPPORTED:
        return STANCE_SUPPORT
    if verdict == VERDICT_CONTRADICTED:
        return STANCE_CONTRADICT
    return STANCE_NEUTRAL


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify temporal-ordering claims for video media via the video verifier."""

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
            features = build_video_features(state.media_reference, claim_text=claim.text, frames=frames)
            result = model.predict(features)
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "temporal_verification", f"Temporal verification failed: {exc}")
            continue

        result = result or {}
        verdict = (result.get("verdict") or [None])[0]
        score = (result.get("confidence") or [None])[0]
        evidence.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="VIDEO_FRAME",
                source_model="video_verifier",
                model_version=result.get("model_version"),
                raw_score=float(score) if score is not None else None,
                calibrated_confidence=float(score) if score is not None else None,
                payload={"verdict": verdict, "predicate": claim.predicate},
                stance=_stance_for_verdict(verdict),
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


__all__ = ["node"]
