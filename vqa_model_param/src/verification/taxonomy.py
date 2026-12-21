"""Canonical hallucination and verdict taxonomy shared across the project.

This module is the single source of truth for verdict labels, claim categories
and error categories. Dataset adapters, models, the agentic graph and the
frontend all import these constants so that label spaces stay consistent.

Design rules enforced here:

* Factual verdicts are kept strictly separate from hallucination categories.
* Every label has a stable integer index for model heads.
* ``INSUFFICIENT_EVIDENCE`` is a first-class verdict, not a hallucination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

# --------------------------------------------------------------------------- #
# Factual verdicts (mutually exclusive, single-label)
# --------------------------------------------------------------------------- #

VERDICT_SUPPORTED = "SUPPORTED"
VERDICT_CONTRADICTED = "CONTRADICTED"
VERDICT_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

VERDICTS: Tuple[str, ...] = (
    VERDICT_SUPPORTED,
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
)
VERDICT_TO_INDEX: Dict[str, int] = {v: i for i, v in enumerate(VERDICTS)}
INDEX_TO_VERDICT: Dict[int, str] = {i: v for v, i in VERDICT_TO_INDEX.items()}

# --------------------------------------------------------------------------- #
# Claim categories (multi-label)
# --------------------------------------------------------------------------- #

CLAIM_OBJECT = "OBJECT"
CLAIM_ATTRIBUTE = "ATTRIBUTE"
CLAIM_COUNT = "COUNT"
CLAIM_SPATIAL = "SPATIAL"
CLAIM_RELATIONSHIP = "RELATIONSHIP"
CLAIM_ACTION = "ACTION"
CLAIM_TEMPORAL = "TEMPORAL"
CLAIM_TEXT = "TEXT"
CLAIM_GENERAL_SEMANTIC = "GENERAL_SEMANTIC"

CLAIM_CATEGORIES: Tuple[str, ...] = (
    CLAIM_OBJECT,
    CLAIM_ATTRIBUTE,
    CLAIM_COUNT,
    CLAIM_SPATIAL,
    CLAIM_RELATIONSHIP,
    CLAIM_ACTION,
    CLAIM_TEMPORAL,
    CLAIM_TEXT,
    CLAIM_GENERAL_SEMANTIC,
)

# --------------------------------------------------------------------------- #
# Hallucination / error categories (multi-label)
# --------------------------------------------------------------------------- #

HALLUCINATION_CATEGORIES: Tuple[str, ...] = (
    CLAIM_OBJECT,           # object hallucination
    CLAIM_ATTRIBUTE,        # attribute hallucination
    CLAIM_COUNT,            # count hallucination
    CLAIM_SPATIAL,          # spatial hallucination
    CLAIM_RELATIONSHIP,     # relationship hallucination
    CLAIM_ACTION,           # action hallucination
    CLAIM_TEMPORAL,         # temporal hallucination
    CLAIM_GENERAL_SEMANTIC,  # general semantic hallucination
    "GROUNDING_HALLUCINATION",
    "SEGMENTATION_HALLUCINATION",
    "FALSE_POSITIVE_GROUNDING",
    "OBJECT_SUBSTITUTION_ERROR",
    "DISTRACTOR_CONFUSION",
    "FALSE_PREMISE",
    "COMPOSITIONAL_REASONING_ERROR",
)
HALLUCINATION_TO_INDEX: Dict[str, int] = {c: i for i, c in enumerate(HALLUCINATION_CATEGORIES)}

# --------------------------------------------------------------------------- #
# Grounding reliability labels (Model 4)
# --------------------------------------------------------------------------- #

GROUNDING_VALID = "VALID_GROUNDING"
GROUNDING_INCORRECT = "INCORRECT_GROUNDING"
GROUNDING_DISTRACTOR = "DISTRACTOR_CONFUSION"
GROUNDING_INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

GROUNDING_LABELS: Tuple[str, ...] = (
    GROUNDING_VALID,
    GROUNDING_INCORRECT,
    GROUNDING_DISTRACTOR,
    GROUNDING_INSUFFICIENT,
)
GROUNDING_TO_INDEX: Dict[str, int] = {g: i for i, g in enumerate(GROUNDING_LABELS)}

# --------------------------------------------------------------------------- #
# Answerability labels (Model 3)
# --------------------------------------------------------------------------- #

ANSWERABLE = "ANSWERABLE"
UNANSWERABLE = "INSUFFICIENT_EVIDENCE"
AMBIGUOUS = "AMBIGUOUS"

ANSWERABILITY_LABELS: Tuple[str, ...] = (ANSWERABLE, UNANSWERABLE, AMBIGUOUS)
ANSWERABILITY_TO_INDEX: Dict[str, int] = {a: i for i, a in enumerate(ANSWERABILITY_LABELS)}

# --------------------------------------------------------------------------- #
# Evidence types (evidence graph)
# --------------------------------------------------------------------------- #

EVIDENCE_TYPES: Tuple[str, ...] = (
    "DETECTION",            # Grounding DINO boxes
    "SEGMENTATION",         # SAM 2 masks
    "IMAGE_TEXT_SIM",       # CLIP/SigLIP region-text similarity
    "SCENE_GRAPH_TRIPLET",  # Visual Genome relation
    "REGION_DESCRIPTION",
    "VIDEO_FRAME",
    "QUESTION_PREMISE",
    "RETRIEVED_DOCUMENT",
    "CAPTION",
    "ANNOTATION",
    "MODEL_PREDICTION",
    "CALIBRATION",
)

# --------------------------------------------------------------------------- #
# Model readiness states
# --------------------------------------------------------------------------- #

MODEL_STATES: Tuple[str, ...] = (
    "NOT_PREPARED",
    "NOT_TRAINED",
    "CHECKPOINT_AVAILABLE",
    "TRAINING",
    "TRAINED",
    "READY",
    "LOADED",
    "INCOMPATIBLE",
    "ERROR",
)

# --------------------------------------------------------------------------- #
# Research / validation statuses
# --------------------------------------------------------------------------- #

VALIDATION_STATUS: Tuple[str, ...] = (
    "PASSED",
    "FAILED",
    "NOT_RUN",
    "BLOCKED",
    "PENDING_GPU_VALIDATION",
)


@dataclass(frozen=True)
class LabelSpace:
    """An ordered, indexed label space with helpers for building heads."""

    name: str
    labels: Tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.labels)

    def to_index(self, label: str) -> int:
        return self.labels.index(label)

    def to_labels(self, indices: Sequence[int]) -> List[str]:
        return [self.labels[i] for i in indices]

    def to_multihot(self, active: Sequence[str]) -> List[float]:
        vec = [0.0] * self.size
        for label in active:
            if label in self.labels:
                vec[self.labels.index(label)] = 1.0
        return vec


VERDICT_SPACE = LabelSpace("verdict", VERDICTS)
CLAIM_CATEGORY_SPACE = LabelSpace("claim_category", CLAIM_CATEGORIES)
HALLUCINATION_SPACE = LabelSpace("hallucination", HALLUCINATION_CATEGORIES)
GROUNDING_SPACE = LabelSpace("grounding", GROUNDING_LABELS)
ANSWERABILITY_SPACE = LabelSpace("answerability", ANSWERABILITY_LABELS)


__all__ = [
    "VERDICT_SUPPORTED",
    "VERDICT_CONTRADICTED",
    "VERDICT_INSUFFICIENT",
    "VERDICTS",
    "VERDICT_TO_INDEX",
    "INDEX_TO_VERDICT",
    "CLAIM_CATEGORIES",
    "HALLUCINATION_CATEGORIES",
    "HALLUCINATION_TO_INDEX",
    "GROUNDING_LABELS",
    "GROUNDING_TO_INDEX",
    "ANSWERABILITY_LABELS",
    "ANSWERABILITY_TO_INDEX",
    "EVIDENCE_TYPES",
    "MODEL_STATES",
    "VALIDATION_STATUS",
    "LabelSpace",
    "VERDICT_SPACE",
    "CLAIM_CATEGORY_SPACE",
    "HALLUCINATION_SPACE",
    "GROUNDING_SPACE",
    "ANSWERABILITY_SPACE",
]
