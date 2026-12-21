"""Node — Claim verification (unified multimodal verdict head).

Runs the trained claim-verification head (``claim_verifier``) on the assembled
multimodal features and emits a ``MODEL_PREDICTION`` evidence record carrying the
head's factual verdict. This complements the task-specific nodes: its evidence is
fused with the rest so the calibrated 3-class verdict model participates in the
final decision.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.features import build_image_features
from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT
from src.verification.taxonomy import VERDICT_CONTRADICTED, VERDICT_SUPPORTED

#: factual verdict -> the stance it contributes to evidence fusion.
_VERDICT_TO_STANCE = {
    VERDICT_SUPPORTED: STANCE_SUPPORT,
    VERDICT_CONTRADICTED: STANCE_CONTRADICT,
}


def _stance_for_verdict(verdict: Optional[str]) -> str:
    return _VERDICT_TO_STANCE.get(verdict or "", STANCE_NEUTRAL)


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify all claims using the trained unified claim-verification head."""

    model = ctx.deps.claim_verifier
    if state.media_type == "video":
        # The claim head consumes image features; video media uses video_action.
        return {
            "trace": traced(state, "claim_verification", skipped=True, reason="non_image_media"),
        }

    claims = list(state.claims)
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "claim_verification", "tool budget exhausted")
            break
        if model is None:
            unavailable = True
            continue
        try:
            features = build_image_features(state.media_reference, texts=[claim.text, state.question])
            result = model.predict(features)
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "claim_verification", f"Claim verification failed: {exc}")
            continue
        result = result or {}
        verdict = (result.get("verdict") or [None])[0]
        confidence = (result.get("confidence") or [None])[0]
        evidence.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="MODEL_PREDICTION",
                source_model="claim_verifier",
                model_version=result.get("model_version"),
                raw_score=float(confidence) if confidence is not None else None,
                calibrated_confidence=float(confidence) if confidence is not None else None,
                payload={"verdict": verdict},
                stance=_stance_for_verdict(verdict),
            )
        )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(
            state, ["claim_verifier unavailable; unified claim verification degraded."]
        )
        errors = record_error(state, "claim_verification", "claim_verifier unavailable", capability="claim_verifier")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "claim_verification", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
