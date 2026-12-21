"""Node 6 — Object verification."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from src.verification.agents.nodes import add_limitations, run_detection
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.claims import MEDIA_NOUNS
from src.verification.evidence import STANCE_CONTRADICT, STANCE_NEUTRAL, STANCE_SUPPORT
from src.verification.taxonomy import CLAIM_ACTION

#: Function words ignored when checking whether a caption corroborates a target.
_CORROBORATION_STOPWORDS = frozenset(
    {
        "the", "a", "an", "this", "that", "these", "those", "in", "on", "of", "at",
        "to", "with", "and", "or", "for", "is", "are", "was", "were", "be", "being",
    }
)


def _media_caption(state: VerificationState) -> str:
    """Concatenate any media captions already produced by media understanding."""

    captions: List[str] = []
    for record in state.evidence:
        if getattr(record, "evidence_type", "") == "CAPTION":
            caption = (getattr(record, "payload", {}) or {}).get("caption")
            if caption:
                captions.append(str(caption))
    return " ".join(captions)


def _resolve_target(claim: Any) -> Any:
    """Pick the object to detect, skipping media/scaffolding nouns.

    A VLM may set ``target_object`` to the medium itself (e.g. "video" in
    "A person appears in the video."), which is never detectable. Prefer the
    first candidate that names a real object, falling back to the original
    ordering when none qualify.
    """

    candidates = [claim.target_object, claim.object, claim.subject]
    for candidate in candidates:
        if not candidate:
            continue
        if str(candidate).strip().lower().split()[-1] not in MEDIA_NOUNS:
            return candidate
    return claim.target_object or claim.object or claim.subject


def _neutralise_action_support(claim: Any, records: List[Any]) -> List[Any]:
    """Downgrade subject-presence support for ACTION claims to neutral.

    A detected subject is a necessary precondition for an action, not evidence
    that the action occurred (``§9``: video-action claims are verified by the
    video verifier and frame evidence). Absence still contradicts, since an
    action cannot happen without its subject.
    """

    if claim.claim_type != CLAIM_ACTION:
        return records
    adjusted: List[Any] = []
    for record in records:
        payload = dict(getattr(record, "payload", {}) or {})
        if payload.get("stance") == STANCE_SUPPORT:
            payload["stance"] = STANCE_NEUTRAL
            record = record.model_copy(update={"payload": payload})
        adjusted.append(record)
    return adjusted


def _caption_corroborates(target: Any, caption: str) -> bool:
    """Report whether ``caption`` mentions the ``target`` object.

    Only meaningful (>=3 char, non-function) tokens are matched so a shared
    stopword does not count as corroboration.
    """

    if not target or not caption:
        return False
    lowered = caption.lower()
    for token in re.findall(r"[a-z0-9]+", str(target).lower()):
        if len(token) >= 3 and token not in _CORROBORATION_STOPWORDS and token in lowered:
            return True
    return False


def _suppress_uncorroborated_absence(records: List[Any], caption: str) -> List[Any]:
    """Downgrade absence-based contradictions the caption refutes.

    A detector can return an empty result because the target is genuinely
    absent *or* because the detector degraded (e.g. a hosted VLM sampled too
    few video frames). When the media caption still mentions the target, the
    two signals disagree, so the absence is treated as inconclusive rather than
    a contradiction (``§37``: never assert a verdict a capability cannot back).
    """

    adjusted: List[Any] = []
    for record in records:
        payload = dict(getattr(record, "payload", {}) or {})
        target = payload.get("target")
        if payload.get("absence") and payload.get("stance") == STANCE_CONTRADICT and _caption_corroborates(target, caption):
            payload["stance"] = STANCE_NEUTRAL
            payload["caption_corroborated"] = True
            limitations = list(getattr(record, "limitations", []) or [])
            note = "Absence contradicted by the media caption; treated as inconclusive."
            if note not in limitations:
                limitations.append(note)
            record = record.model_copy(update={"payload": payload, "limitations": limitations})
        adjusted.append(record)
    return adjusted


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify object-existence claims using the object detector."""

    claims = [c for c in state.claims if "object_verification" in state.routing.get(c.claim_id, [])]
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []
    caption = _media_caption(state)

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "object_verification", "tool budget exhausted")
            break
        target = _resolve_target(claim)
        result = run_detection(ctx, state, claim, node_name="object_verification", target=target)
        if result is None:
            unavailable = True
            continue
        result = _suppress_uncorroborated_absence(result, caption)
        evidence.extend(_neutralise_action_support(claim, result))
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["object_detector unavailable; object verification degraded."])
        errors = record_error(state, "object_verification", "object_detector unavailable", capability="object_detector")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "object_verification", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
