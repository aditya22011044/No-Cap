"""Evidence fusion (consensus) across independent evidence records.

Fusion aggregates the *stances* of independent evidence records attached to a
claim into a single calibrated factual verdict. Direct visual evidence is
weighted above background/retrieved text so that general knowledge can never
override what the image/video actually shows.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.utils.logging_utils import get_logger
from src.verification.taxonomy import (
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
    VERDICTS,
)

_logger = get_logger(__name__)

_STANCE_SUPPORT = "support"
_STANCE_CONTRADICT = "contradict"
_DIRECT_VISUAL_TYPES = frozenset(
    {
        "DETECTION",
        "SEGMENTATION",
        "IMAGE_TEXT_SIM",
        "SCENE_GRAPH_TRIPLET",
        "REGION_DESCRIPTION",
        "VIDEO_FRAME",
    }
)


class FusionResult(BaseModel):
    """Fused verdict for one claim derived from its evidence records."""

    claim_id: Optional[str] = None
    verdict: str = VERDICT_INSUFFICIENT
    confidence: float = 0.0
    evidence_completeness: float = 0.0
    rationale: str = ""
    supporting_evidence_ids: List[str] = Field(default_factory=list)
    contradicting_evidence_ids: List[str] = Field(default_factory=list)
    neutral_evidence_ids: List[str] = Field(default_factory=list)
    support_score: float = 0.0
    contradict_score: float = 0.0
    has_direct_visual_evidence: bool = False
    probabilities: Dict[str, float] = Field(default_factory=dict)
    background_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def _record_attr(record: Any, name: str, default: Any = None) -> Any:
    if isinstance(record, dict):
        return record.get(name, default)
    return getattr(record, name, default)


def _stance(record: Any) -> str:
    payload = _record_attr(record, "payload", {}) or {}
    stance = None
    if isinstance(payload, dict):
        stance = payload.get("stance")
    if stance is None:
        stance = _record_attr(record, "stance", None)
    if stance in {_STANCE_SUPPORT, _STANCE_CONTRADICT}:
        return stance
    return "neutral"


def _evidence_id(record: Any, index: int) -> str:
    ident = _record_attr(record, "evidence_id", None)
    return str(ident) if ident else f"evidence_{index}"


def _weight(record: Any) -> float:
    for name in ("calibrated_confidence", "raw_score", "score"):
        value = _record_attr(record, name, None)
        if value is not None:
            try:
                return max(0.0, min(1.0, float(value)))
            except (TypeError, ValueError):
                continue
    return 1.0


def _is_direct_visual(record: Any) -> bool:
    return _record_attr(record, "evidence_type", None) in _DIRECT_VISUAL_TYPES


def _probabilities(support_score: float, contradict_score: float, confidence: float) -> Dict[str, float]:
    """Normalise stance scores into a per-verdict probability distribution."""

    denom = support_score + contradict_score
    if denom <= 0:
        return {VERDICT_SUPPORTED: 0.0, VERDICT_CONTRADICTED: 0.0, VERDICT_INSUFFICIENT: 1.0}
    p_support = (support_score / denom) * confidence
    p_contradict = (contradict_score / denom) * confidence
    p_insufficient = max(0.0, 1.0 - p_support - p_contradict)
    return {
        VERDICT_SUPPORTED: round(p_support, 6),
        VERDICT_CONTRADICTED: round(p_contradict, 6),
        VERDICT_INSUFFICIENT: round(p_insufficient, 6),
    }


def fuse_evidence(
    records: Sequence[Any],
    *,
    claim_id: Optional[str] = None,
    margin: float = 0.15,
    min_completeness: float = 0.0,
    verdict_threshold: float = 0.5,
    abstain_below_confidence: float = 0.45,
    require_evidence_for_support: bool = True,
) -> FusionResult:
    """Fuse the evidence records for a single claim into a :class:`FusionResult`."""

    if claim_id is not None:
        records = [r for r in records if _record_attr(r, "claim_id", None) == claim_id]

    support_ids: List[str] = []
    contradict_ids: List[str] = []
    neutral_ids: List[str] = []
    support_score = 0.0
    contradict_score = 0.0
    has_visual = False

    for index, record in enumerate(records):
        evidence_id = _evidence_id(record, index)
        stance = _stance(record)
        weight = _weight(record)
        if _is_direct_visual(record):
            weight *= 1.5  # direct visual evidence outweighs background knowledge
            has_visual = True
        if stance == _STANCE_SUPPORT:
            support_ids.append(evidence_id)
            support_score += weight
        elif stance == _STANCE_CONTRADICT:
            contradict_ids.append(evidence_id)
            contradict_score += weight
        else:
            neutral_ids.append(evidence_id)

    total = len(records)
    completeness = min(1.0, (len(support_ids) + len(contradict_ids) + len(neutral_ids)) / 3.0) if total else 0.0
    denom = support_score + contradict_score
    confidence = abs(support_score - contradict_score) / denom if denom > 0 else 0.0
    background_only = support_score > contradict_score + margin and not has_visual
    probabilities = _probabilities(support_score, contradict_score, confidence)

    if total == 0 or denom <= 0:
        return FusionResult(
            claim_id=claim_id,
            verdict=VERDICT_INSUFFICIENT,
            confidence=0.0,
            evidence_completeness=round(completeness, 6),
            rationale="No usable evidence records were available for this claim.",
            supporting_evidence_ids=support_ids,
            contradicting_evidence_ids=contradict_ids,
            neutral_evidence_ids=neutral_ids,
            support_score=round(support_score, 6),
            contradict_score=round(contradict_score, 6),
            has_direct_visual_evidence=has_visual,
            probabilities=probabilities,
            background_only=background_only,
        )

    if contradict_score > support_score + margin:
        verdict = VERDICT_CONTRADICTED
        rationale = "Contradicting evidence outweighs supporting evidence."
    elif support_score > contradict_score + margin:
        if require_evidence_for_support and not has_visual:
            verdict = VERDICT_INSUFFICIENT
            rationale = "Support comes only from background knowledge, not direct visual evidence."
        else:
            verdict = VERDICT_SUPPORTED
            rationale = "Evidence supports the claim."
    else:
        verdict = VERDICT_INSUFFICIENT
        rationale = "Evidence is balanced or insufficient to decide."

    if verdict != VERDICT_INSUFFICIENT and confidence < abstain_below_confidence:
        verdict = VERDICT_INSUFFICIENT
        rationale = "Confidence below the abstention threshold."
    if verdict != VERDICT_INSUFFICIENT and confidence < verdict_threshold:
        verdict = VERDICT_INSUFFICIENT
        rationale = "Confidence below the configured decision threshold."
    if verdict != VERDICT_INSUFFICIENT and completeness < min_completeness:
        verdict = VERDICT_INSUFFICIENT
        rationale = "Evidence completeness below the configured threshold."

    return FusionResult(
        claim_id=claim_id,
        verdict=verdict,
        confidence=round(confidence, 6),
        evidence_completeness=round(completeness, 6),
        rationale=rationale,
        supporting_evidence_ids=support_ids,
        contradicting_evidence_ids=contradict_ids,
        neutral_evidence_ids=neutral_ids,
        support_score=round(support_score, 6),
        contradict_score=round(contradict_score, 6),
        has_direct_visual_evidence=has_visual,
        probabilities=probabilities,
        background_only=background_only,
    )


def fuse_by_claim(
    records: Iterable[Any],
    *,
    margin: float = 0.15,
    min_completeness: float = 0.0,
    verdict_threshold: float = 0.5,
    abstain_below_confidence: float = 0.45,
    require_evidence_for_support: bool = True,
) -> Dict[str, FusionResult]:
    """Fuse evidence grouped by ``claim_id``. Returns ``{claim_id: FusionResult}``."""

    grouped: Dict[str, List[Any]] = defaultdict(list)
    for record in records:
        claim_id = _record_attr(record, "claim_id", None)
        if claim_id:
            grouped[str(claim_id)].append(record)
    return {
        claim_id: fuse_evidence(
            items,
            claim_id=claim_id,
            margin=margin,
            min_completeness=min_completeness,
            verdict_threshold=verdict_threshold,
            abstain_below_confidence=abstain_below_confidence,
            require_evidence_for_support=require_evidence_for_support,
        )
        for claim_id, items in grouped.items()
    }


def verdict_index(verdict: str) -> int:
    """Return the integer index of a verdict (raises for unknown verdicts)."""

    return VERDICTS.index(verdict)


__all__ = ["FusionResult", "fuse_evidence", "fuse_by_claim", "verdict_index"]
