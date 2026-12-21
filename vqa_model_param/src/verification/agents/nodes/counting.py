"""Node 8 — Counting."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, label_matches, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_SUPPORT


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Count detected instances of a target object and compare to the claim."""

    claims = [c for c in state.claims if "counting" in state.routing.get(c.claim_id, [])]
    detector = ctx.deps.object_detector
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []
    max_boxes = int(ctx.get("grounding.max_boxes", 20))

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "counting", "tool budget exhausted")
            break
        if detector is None:
            unavailable = True
            continue
        try:
            detections = detector.detect(
                state.media_reference,
                labels=[claim.target_object] if claim.target_object else None,
                max_boxes=max_boxes,
            )
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "counting", f"Counting failed: {exc}")
            continue

        count = 0
        for detection in detections or []:
            if isinstance(detection, dict) and label_matches(detection.get("label"), claim.target_object):
                count += 1
        matches: Optional[bool] = None
        if claim.target_count is not None:
            matches = count == claim.target_count
        evidence.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="DETECTION",
                source_model="object_detector",
                raw_score=float(count),
                calibrated_confidence=0.8,
                payload={"detected_count": count, "target_count": claim.target_count, "target_object": claim.target_object},
                stance=STANCE_SUPPORT if matches else STANCE_CONTRADICT,
            )
        )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["object_detector unavailable; counting degraded."])
        errors = record_error(state, "counting", "object_detector unavailable", capability="object_detector")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "counting", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
