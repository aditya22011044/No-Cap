"""Synthetic hallucination-claim generation with strict labelling discipline.

Given ground-truth records (positive claims, QA pairs), this module proposes
*modified* claims (object swaps, count/attribute perturbations) for use as
weakly-supervised hallucination examples.

Two rules are enforced absolutely:

1. **A modified claim is NOT assumed false.** A generative edit is a *candidate*
   hallucination, not a verified one, so ``verdict`` stays ``None`` until a human
   (or an independent evidence check) confirms it. The proposed error type is
   stored separately as ``proposed_hallucination_types``.
2. **Weakly-supervised candidates are kept separate from human-validated data.**
   Every candidate carries a ``supervision`` tag; only candidates that have been
   reviewed gain ``is_human_validated=True``.

All candidates are parked in a human annotation review queue JSON under
``processed_data`` so a reviewer can accept/reject them out of band.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from src.data.leakage import canonical_media_id
from src.data.schema import NOCAPBenchRecord
from src.utils.io import atomic_write_json
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths
from src.verification.taxonomy import HALLUCINATION_CATEGORIES, VERDICTS

__all__ = [
    "SyntheticClaim",
    "generate_synthetic_claims",
    "validate_candidate_labels",
    "build_review_queue",
    "to_nocap_record",
    "split_by_supervision",
]

_LOGGER = get_logger(__name__)

WEAKLY_SUPERVISED = "weakly_supervised"
HUMAN_VALIDATED = "human_validated"

#: Default object substitutions for simple counterfactual generation.
DEFAULT_OBJECT_SWAPS: dict[str, str] = {}


@dataclass
class SyntheticClaim:
    """A proposed (unverified) synthetic hallucination candidate."""

    candidate_id: str
    source_sample_id: str
    source_dataset: str
    modification_type: str
    modified_claim: str
    original_claim: Optional[str] = None
    canonical_media_id: Optional[str] = None
    media_type: Optional[str] = None
    media_reference: Optional[str] = None
    claim_type: Optional[str] = None
    proposed_hallucination_types: list[str] = field(default_factory=list)
    proposed_verdict: Optional[str] = None  # hypothesis only; record verdict stays None
    verdict: Optional[str] = None  # deliberately None: modification is NOT assumed false
    supervision: str = WEAKLY_SUPERVISED
    is_human_validated: bool = False
    label_valid: bool = True
    needs_review: bool = True
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def generate_synthetic_claims(
    records: Iterable[NOCAPBenchRecord],
    *,
    object_swaps: Optional[dict[str, str]] = None,
    max_per_record: int = 1,
) -> Iterator[SyntheticClaim]:
    """Generate object-swap / attribute / count synthetic candidates.

    Only records with a positive ``target_object`` (or a usable claim) produce
    counterfactual candidates; a candidate is never assumed to be false.
    """

    swaps = object_swaps if object_swaps is not None else DEFAULT_OBJECT_SWAPS
    for record in records:
        produced = 0
        for candidate in _candidates_for(record, swaps):
            if produced >= max_per_record:
                break
            produced += 1
            yield candidate


def _candidates_for(record: NOCAPBenchRecord, swaps: dict[str, str]) -> Iterator[SyntheticClaim]:
    target = record.target_object
    if target and swaps:
        replacement = swaps.get(str(target).lower())
        if replacement:
            yield _swap_candidate(record, str(target), replacement)
            return
    if record.target_count is not None:
        yield _count_candidate(record)
        return
    if record.claim_text:
        yield _negation_candidate(record)


def _base_candidate(record: NOCAPBenchRecord, modification_type: str, claim: str) -> SyntheticClaim:
    media_id = canonical_media_id(record) or None
    candidate = SyntheticClaim(
        candidate_id=f"synthetic:{record.sample_id}:{modification_type}",
        source_sample_id=record.sample_id,
        source_dataset=record.source_dataset,
        modification_type=modification_type,
        modified_claim=claim,
        original_claim=record.claim_text,
        canonical_media_id=media_id,
        media_type=record.media_type,
        media_reference=record.media_reference,
        claim_type=record.claim_type,
        supervision=WEAKLY_SUPERVISED,
        is_human_validated=False,
        verdict=None,
    )
    return candidate


def _finalize(candidate: SyntheticClaim) -> SyntheticClaim:
    """Validate the candidate labels *after* the proposed types are set."""

    problems = validate_candidate_labels(candidate)
    candidate.label_valid = not problems
    for problem in problems:
        if problem not in candidate.notes:
            candidate.notes.append(problem)
    return candidate


def _swap_candidate(record: NOCAPBenchRecord, original: str, replacement: str) -> SyntheticClaim:
    candidate = _base_candidate(
        record, "object_swap", f"The image contains a {replacement}."
    )
    candidate.proposed_hallucination_types = ["OBJECT", "OBJECT_SUBSTITUTION_ERROR"]
    candidate.proposed_verdict = "CONTRADICTED"  # hypothesis only
    candidate.notes.append(f"Swapped '{original}' -> '{replacement}' (unverified).")
    return _finalize(candidate)


def _count_candidate(record: NOCAPBenchRecord) -> SyntheticClaim:
    original = int(record.target_count or 0)
    perturbed = original + 1
    candidate = _base_candidate(
        record,
        "count_perturbation",
        f"There are {perturbed} {record.target_object or 'object'}(s) in the image.",
    )
    candidate.proposed_hallucination_types = ["COUNT"]
    candidate.proposed_verdict = "CONTRADICTED"
    candidate.notes.append(f"Count perturbed {original} -> {perturbed} (unverified).")
    return _finalize(candidate)


def _negation_candidate(record: NOCAPBenchRecord) -> SyntheticClaim:
    candidate = _base_candidate(record, "negation", f"It is not true that: {record.claim_text}")
    candidate.proposed_hallucination_types = ["GENERAL_SEMANTIC"]
    candidate.proposed_verdict = None
    candidate.notes.append("Negation candidate; requires evidence to label (unverified).")
    return _finalize(candidate)


def validate_candidate_labels(candidate: SyntheticClaim) -> list[str]:
    """Return a list of label problems (empty means the labels are valid).

    The candidate's ``verdict`` must be ``None`` (unverified) and every proposed
    hallucination type must come from the canonical taxonomy.
    """

    problems: list[str] = []
    if candidate.verdict is not None and candidate.verdict not in VERDICTS:
        problems.append(f"verdict {candidate.verdict!r} is not in the taxonomy.")
    if candidate.verdict is not None:
        problems.append("A synthetic modification must not assert a verdict (leave it None).")
    for label in candidate.proposed_hallucination_types:
        if label not in HALLUCINATION_CATEGORIES:
            problems.append(f"hallucination label {label!r} is not in the taxonomy.")
    if candidate.supervision not in {WEAKLY_SUPERVISED, HUMAN_VALIDATED}:
        problems.append(f"unknown supervision tag {candidate.supervision!r}.")
    if candidate.is_human_validated and candidate.supervision != HUMAN_VALIDATED:
        problems.append("is_human_validated=True requires supervision=human_validated.")
    return problems


def to_nocap_record(candidate: SyntheticClaim) -> NOCAPBenchRecord:
    """Convert a candidate into a (still unverified) :class:`NOCAPBenchRecord`."""

    if not candidate.label_valid:
        raise ValueError(
            f"Candidate {candidate.candidate_id!r} has invalid labels: {candidate.notes}"
        )
    return NOCAPBenchRecord(
        sample_id=candidate.candidate_id,
        source_dataset=candidate.source_dataset,
        source_record_id=candidate.source_sample_id,
        canonical_media_id=candidate.canonical_media_id,
        media_type=candidate.media_type,
        media_reference=candidate.media_reference,
        claim_text=candidate.modified_claim,
        claim_type=candidate.claim_type,
        verdict=None,  # never assume the modification is false
        hallucination_type=list(candidate.proposed_hallucination_types) or None,
        annotation_source="claim_generation/synthetic",
        annotation_quality="synthetic",
        validation_status="PENDING",
        is_synthetic=True,
        is_human_validated=candidate.is_human_validated,
    )


def build_review_queue(
    candidates: Iterable[SyntheticClaim],
    *,
    path: str | os.PathLike[str] | None = None,
) -> Path:
    """Write the human annotation review queue JSON under ``processed_data``."""

    target = (
        Path(path)
        if path is not None
        else get_paths().processed_data / "annotation_review_queue.json"
    )
    items = [candidate.to_dict() for candidate in candidates]
    payload = {
        "queue": "annotation_review",
        "count": len(items),
        "note": "Synthetic candidates are unverified; a human reviewer must accept/reject each.",
        "items": items,
    }
    atomic_write_json(target, payload)
    _LOGGER.info("Wrote annotation review queue (%s items) to %s", len(items), target)
    return target


def split_by_supervision(
    candidates: Iterable[SyntheticClaim],
) -> dict[str, list[SyntheticClaim]]:
    """Separate weakly-supervised candidates from human-validated ones."""

    groups: dict[str, list[SyntheticClaim]] = {WEAKLY_SUPERVISED: [], HUMAN_VALIDATED: []}
    for candidate in candidates:
        groups.setdefault(candidate.supervision, []).append(candidate)
    return groups
