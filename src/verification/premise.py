"""Question-premise validation (false-premise detection).

Given a question and the available evidence, determine whether the question's
presuppositions hold. The verifier must not force an answer to an invalid question;
when evidence is insufficient it abstains with ``INSUFFICIENT_EVIDENCE``.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.utils.logging_utils import get_logger
from src.verification.claims import MEDIA_NOUNS
from src.verification.taxonomy import VERDICT_INSUFFICIENT

_logger = get_logger(__name__)

PREMISE_OK = "OK"
PREMISE_FALSE = "FALSE_PREMISE"
PREMISE_INSUFFICIENT = VERDICT_INSUFFICIENT

_PREMISE_NEGATIVES = ("not", "never", "no", "without", "isn't", "aren't", "doesn't")
_ENTITY_RE = re.compile(r"\b(?:the|a|an|this|that|these|those)\s+([a-z][a-z\-]*(?:\s+[a-z][a-z\-]*)?)")
_TOKEN_RE = re.compile(r"[A-Za-z0-9']+")


class PremiseCheck(BaseModel):
    """The result of checking one presupposition against evidence."""

    premise: str
    status: str  # OK | FALSE_PREMISE | INSUFFICIENT_EVIDENCE
    matched_object: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)
    detail: Optional[str] = None


class PremiseResult(BaseModel):
    """Aggregate premise-verification result for a question."""

    status: str
    checks: List[PremiseCheck] = Field(default_factory=list)
    is_valid_question: bool = True
    detail: Optional[str] = None

    @property
    def has_false_premise(self) -> bool:
        return self.status == PREMISE_FALSE


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _evidence_labels(evidence: Iterable[Any]) -> List[str]:
    labels: List[str] = []
    for record in evidence:
        data = record if isinstance(record, dict) else getattr(record, "payload", None) or {}
        if not isinstance(data, dict):
            data = {}
        for key in ("label", "object", "target_object", "text", "description", "region_description"):
            value = data.get(key) if isinstance(data, dict) else None
            if value:
                labels.append(str(value).lower())
        record_label = getattr(record, "evidence_type", None)
        if record_label == "DETECTION" and not data.get("label"):
            labels.append("")
    return [label for label in labels if label]


def _has_evidence(evidence: Sequence[Any]) -> bool:
    return len(evidence) > 0


def _matches_label(premise: str, labels: Sequence[str]) -> Optional[str]:
    premise_tokens = set(_tokenize(premise))
    for label in labels:
        label_tokens = set(_tokenize(label))
        if premise_tokens & label_tokens:
            return label
        if premise and premise in label:
            return label
    return None


def extract_premises(question: Optional[str]) -> List[str]:
    """Extract presupposed entities from a question (determiners + noun phrases)."""

    if not question:
        return []
    premises: List[str] = []
    for match in _ENTITY_RE.finditer(question.lower()):
        phrase = match.group(1).strip()
        if not phrase:
            continue
        if phrase.split()[0] in MEDIA_NOUNS:
            continue
        if phrase not in premises:
            premises.append(phrase)
    return premises


def check_premises(
    question: Optional[str],
    evidence: Sequence[Any],
    *,
    available_objects: Optional[Sequence[str]] = None,
) -> PremiseResult:
    """Verify the question's presuppositions against available evidence."""

    premises = extract_premises(question)
    if not question or not premises:
        return PremiseResult(status=PREMISE_OK, detail="No presupposed entities detected.")

    labels = list(available_objects or []) + _evidence_labels(evidence)
    checks: List[PremiseCheck] = []
    any_false = False
    any_insufficient = False

    for premise in premises:
        matched = _matches_label(premise, labels)
        if matched is not None:
            checks.append(PremiseCheck(premise=premise, status=PREMISE_OK, matched_object=matched))
            continue
        if _has_evidence(evidence) or available_objects:
            # Evidence exists but does not support the premise -> false premise.
            checks.append(
                PremiseCheck(
                    premise=premise,
                    status=PREMISE_FALSE,
                    detail="Presupposed entity not present in available evidence.",
                )
            )
            any_false = True
        else:
            checks.append(
                PremiseCheck(
                    premise=premise,
                    status=PREMISE_INSUFFICIENT,
                    detail="No evidence available to confirm the premise.",
                )
            )
            any_insufficient = True

    if any_false:
        return PremiseResult(
            status=PREMISE_FALSE,
            checks=checks,
            is_valid_question=False,
            detail="Question contains a false presupposition.",
        )
    if any_insufficient:
        return PremiseResult(
            status=PREMISE_INSUFFICIENT,
            checks=checks,
            is_valid_question=True,
            detail="Insufficient evidence to validate the question premise.",
        )
    return PremiseResult(status=PREMISE_OK, checks=checks, detail="All presuppositions hold.")


__all__ = [
    "PremiseCheck",
    "PremiseResult",
    "check_premises",
    "extract_premises",
    "PREMISE_OK",
    "PREMISE_FALSE",
    "PREMISE_INSUFFICIENT",
]
