"""Node 9 — Spatial reasoning."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, label_matches, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_SUPPORT, STANCE_NEUTRAL


def _box_center(box: List[float]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _relations(subject_box: List[float], object_box: List[float]) -> Dict[str, bool]:
    sx, sy = _box_center(subject_box)
    ox, oy = _box_center(object_box)
    return {
        "left": sx < ox,
        "right": sx > ox,
        "above": sy < oy,
        "below": sy > oy,
    }


def _predicate_satisfied(predicate: Optional[str], rel: Dict[str, bool]) -> bool:
    if not predicate:
        return False
    p = predicate.lower()
    if "left" in p:
        return rel["left"]
    if "right" in p:
        return rel["right"]
    if "above" in p or "over" in p or "on top" in p:
        return rel["above"]
    if "below" in p or "under" in p or "beneath" in p:
        return rel["below"]
    return False


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify spatial relations between two objects using detector boxes."""

    claims = [c for c in state.claims if "spatial_reasoning" in state.routing.get(c.claim_id, [])]
    detector = ctx.deps.object_detector
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "spatial_reasoning", "tool budget exhausted")
            break
        if detector is None:
            unavailable = True
            continue
        try:
            detections = detector.detect(
                state.media_reference,
                labels=[label for label in (claim.subject, claim.object) if label],
            )
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "spatial_reasoning", f"Spatial reasoning failed: {exc}")
            continue

        subject_box = _find_box(detections, claim.subject)
        object_box = _find_box(detections, claim.object)
        if subject_box is None or object_box is None:
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="DETECTION",
                    source_model="object_detector",
                    calibrated_confidence=None,
                    payload={"subject": claim.subject, "object": claim.object, "resolved": False},
                    limitations=["Could not localise both objects for spatial reasoning."],
                    stance=STANCE_NEUTRAL,
                )
            )
        else:
            rel = _relations(subject_box, object_box)
            satisfied = _predicate_satisfied(claim.predicate, rel)
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="DETECTION",
                    source_model="object_detector",
                    coordinates=subject_box,
                    calibrated_confidence=0.8,
                    payload={"relations": rel, "predicate": claim.predicate},
                    stance=STANCE_SUPPORT if satisfied else STANCE_CONTRADICT,
                )
            )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["object_detector unavailable; spatial reasoning degraded."])
        errors = record_error(state, "spatial_reasoning", "object_detector unavailable", capability="object_detector")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "spatial_reasoning", claims=len(done), unavailable=unavailable),
    }


def _find_box(detections: Any, label: Optional[str]) -> Optional[List[float]]:
    for detection in detections or []:
        if not isinstance(detection, dict):
            continue
        if label_matches(detection.get("label"), label):
            box = detection.get("box") or detection.get("bbox")
            if isinstance(box, (list, tuple)) and len(box) == 4:
                return [float(v) for v in box]
    return None


__all__ = ["node"]
