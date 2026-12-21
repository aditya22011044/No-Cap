"""Graph node package.

Shared helpers for building evidence records and calling injectable services.
Each node module exposes ``node(state, ctx) -> dict`` returning a partial state
update and degrades gracefully (recording errors/limitations) when a model is
unavailable instead of crashing.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.utils.errors import ModelNotReadyError
from src.utils.io import stable_hash
from src.utils.logging_utils import get_logger
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.claims import Claim
from src.verification.evidence import (
    STANCE_CONTRADICT,
    STANCE_NEUTRAL,
    STANCE_SUPPORT,
    EvidenceRecord,
)

_logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


def _tokens(text: Optional[str]) -> set:
    return set(_TOKEN_RE.findall((text or "").lower()))


def media_id_of(state: VerificationState) -> Optional[str]:
    return state.flags.get("media_id")


def label_matches(a: Optional[str], b: Optional[str]) -> bool:
    """Fuzzy match between a detected label and a claim target (token overlap/substring)."""

    if not a or not b:
        return False
    a_l, b_l = a.lower().strip(), b.lower().strip()
    if a_l == b_l:
        return True
    ta, tb = _tokens(a_l), _tokens(b_l)
    if ta and tb and (ta & tb):
        return True
    return a_l in b_l or b_l in a_l


def make_evidence(
    state: VerificationState,
    *,
    claim_id: Optional[str],
    evidence_type: str,
    source_model: Optional[str] = None,
    model_version: Optional[str] = None,
    coordinates: Optional[List[float]] = None,
    timestamps: Optional[List[float]] = None,
    raw_score: Optional[float] = None,
    calibrated_confidence: Optional[float] = None,
    artifact_reference: Optional[str] = None,
    limitations: Optional[Sequence[str]] = None,
    payload: Optional[Dict[str, Any]] = None,
    stance: str = STANCE_NEUTRAL,
) -> EvidenceRecord:
    """Build an :class:`EvidenceRecord` with a deterministic id."""

    merged_payload: Dict[str, Any] = dict(payload or {})
    merged_payload["stance"] = stance
    evidence_id = "ev_" + stable_hash(
        {
            "analysis_id": state.analysis_id,
            "claim_id": claim_id,
            "media_id": media_id_of(state),
            "type": evidence_type,
            "payload": merged_payload,
            "coordinates": coordinates,
            "timestamps": timestamps,
        }
    )[:16]
    return EvidenceRecord(
        evidence_id=evidence_id,
        analysis_id=state.analysis_id,
        claim_id=claim_id,
        media_id=media_id_of(state),
        evidence_type=evidence_type,
        source_model=source_model,
        model_version=model_version,
        coordinates=list(coordinates) if coordinates else None,
        timestamps=list(timestamps) if timestamps else None,
        raw_score=raw_score,
        calibrated_confidence=calibrated_confidence,
        artifact_reference=artifact_reference,
        limitations=list(limitations or []),
        payload=merged_payload,
    )


def add_limitations(state: VerificationState, messages: Iterable[str]) -> List[str]:
    existing = list(state.flags.get("limitations", []))
    for message in messages:
        if message and message not in existing:
            existing.append(message)
    return existing


def unavailable_update(state: VerificationState, node: str, capability: str, claim_id: Optional[str] = None) -> Dict[str, Any]:
    """Partial update recording that a capability was unavailable (graceful degradation)."""

    message = f"Capability '{capability}' unavailable; node '{node}' degraded gracefully."
    limitations = add_limitations(state, [message])
    flags = dict(state.flags)
    flags["limitations"] = limitations
    return {
        "errors": record_error(state, node, message, capability=capability, claim_id=claim_id),
        "trace": traced(state, node, degraded=True, capability=capability),
        "flags": flags,
    }


def _box_of(detection: Dict[str, Any]) -> Optional[List[float]]:
    box = detection.get("box") or detection.get("bbox") or detection.get("coordinates")
    if isinstance(box, (list, tuple)) and len(box) == 4:
        return [float(v) for v in box]
    return None


def run_detection(
    ctx: VerificationContext,
    state: VerificationState,
    claim: Claim,
    *,
    node_name: str,
    target: Optional[str],
    label_field: str = "label",
) -> Optional[List[EvidenceRecord]]:
    """Run the object detector for ``claim`` and produce evidence records.

    Returns ``None`` if the detector capability is unavailable.
    """

    detector = ctx.deps.object_detector
    if detector is None:
        return None
    box_threshold = float(ctx.get("grounding.box_threshold", 0.30))
    text_threshold = float(ctx.get("grounding.text_threshold", 0.25))
    max_boxes = int(ctx.get("grounding.max_boxes", 20))
    try:
        detections = detector.detect(
            state.media_reference,
            labels=[target] if target else None,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            max_boxes=max_boxes,
        )
    except ModelNotReadyError:
        return None
    except Exception as exc:  # pragma: no cover - defensive
        _logger.warning("Detector failed in %s: %s", node_name, exc)
        return []

    records: List[EvidenceRecord] = []
    matched = False
    best_score = 0.0
    for detection in detections or []:
        if not isinstance(detection, dict):
            continue
        label = detection.get(label_field) or detection.get("object")
        score = float(detection.get("score", detection.get("confidence", 0.5)) or 0.5)
        best_score = max(best_score, score)
        is_match = label_matches(label, target) if target else True
        matched = matched or is_match
        records.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="DETECTION",
                source_model="object_detector",
                coordinates=_box_of(detection),
                raw_score=score,
                calibrated_confidence=score,
                payload={"label": label, "target": target},
                stance=STANCE_SUPPORT if is_match else STANCE_CONTRADICT,
            )
        )
    if target and not matched:
        # Absence-based contradictory evidence (flagged as weaker).
        records.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="DETECTION",
                source_model="object_detector",
                calibrated_confidence=max(0.5, 1.0 - best_score) * 0.6,
                payload={"label": None, "target": target, "absence": True},
                limitations=["Absence-based evidence is weaker than a positive detection."],
                stance=STANCE_CONTRADICT,
            )
        )
    return records


def run_scene_graph(
    ctx: VerificationContext,
    state: VerificationState,
    claim: Claim,
    *,
    node_name: str,
) -> Optional[List[EvidenceRecord]]:
    provider = ctx.deps.scene_graph
    if provider is None:
        return None
    try:
        triplets = provider.triplets(state.media_reference)
    except ModelNotReadyError:
        return None
    except Exception as exc:  # pragma: no cover - defensive
        _logger.warning("Scene graph failed in %s: %s", node_name, exc)
        return []

    records: List[EvidenceRecord] = []
    for triplet in triplets or []:
        if isinstance(triplet, dict):
            subject = triplet.get("subject")
            predicate = triplet.get("predicate") or triplet.get("relation")
            obj = triplet.get("object")
            score = float(triplet.get("score", 0.5) or 0.5)
        elif isinstance(triplet, (list, tuple)) and len(triplet) == 3:
            subject, predicate, obj = triplet
            score = 0.5
        else:
            continue
        matches = (
            label_matches(subject, claim.subject) and label_matches(obj, claim.object)
        ) or label_matches(predicate, claim.predicate)
        records.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="SCENE_GRAPH_TRIPLET",
                source_model="scene_graph",
                raw_score=score,
                calibrated_confidence=score,
                payload={"triplet": [subject, predicate, obj]},
                stance=STANCE_SUPPORT if matches else STANCE_CONTRADICT,
            )
        )
    return records


__all__ = [
    "media_id_of",
    "label_matches",
    "make_evidence",
    "add_limitations",
    "unavailable_update",
    "run_detection",
    "run_scene_graph",
    "STANCE_SUPPORT",
    "STANCE_CONTRADICT",
    "STANCE_NEUTRAL",
]
