"""Node 11 — Grounding (region-level grounding reliability)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.features import build_image_features
from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT
from src.verification.taxonomy import GROUNDING_VALID


def _stance_for(label: Optional[str]) -> str:
    if label == GROUNDING_VALID:
        return STANCE_SUPPORT
    if label in {"INCORRECT_GROUNDING", "DISTRACTOR_CONFUSION"}:
        return STANCE_CONTRADICT
    return STANCE_NEUTRAL


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify object grounding using the grounding-reliability model."""

    claims = [c for c in state.claims if "grounding" in state.routing.get(c.claim_id, [])]
    model = ctx.deps.grounding_verifier
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "grounding", "tool budget exhausted")
            break
        if model is None:
            unavailable = True
            continue
        try:
            features = build_image_features(state.media_reference, texts=[claim.text])
            result = model.predict(features)
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "grounding", f"Grounding failed: {exc}")
            continue
        result = result or {}
        label = (result.get("grounding") or [None])[0]
        score = (result.get("confidence") or [None])[0]
        evidence.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="MODEL_PREDICTION",
                source_model="grounding_verifier",
                model_version=result.get("model_version"),
                coordinates=result.get("box"),
                raw_score=float(score) if score is not None else None,
                calibrated_confidence=float(score) if score is not None else None,
                payload={"grounding_label": label, "target": claim.target_object or claim.object},
                stance=_stance_for(label),
            )
        )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["grounding_verifier unavailable; grounding degraded."])
        errors = record_error(state, "grounding", "grounding_verifier unavailable", capability="grounding_verifier")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "grounding", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
