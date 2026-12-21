"""Visual answerability & uncertainty dataset (Model 3).

Predicts one of :data:`~src.verification.taxonomy.ANSWERABILITY_LABELS`
(``ANSWERABLE`` / ``INSUFFICIENT_EVIDENCE`` / ``AMBIGUOUS``) from quality, clip,
text and evidence features. Because NO-CAP-Bench does not carry an explicit
answerability field, the label is derived deterministically from the record
(see :func:`derive_answerability`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from src.data.schema import NOCAPBenchRecord
from src.ml.datasets import IGNORE_INDEX, BaseFeatureDataset
from src.verification.taxonomy import (
    AMBIGUOUS,
    ANSWERABLE,
    ANSWERABILITY_TO_INDEX,
    UNANSWERABLE,
    VERDICT_INSUFFICIENT,
)


def derive_answerability(record: NOCAPBenchRecord, *, ambiguity_threshold: int = 2) -> Optional[str]:
    """Derive an answerability label from a NO-CAP-Bench record.

    Priority: an ``INSUFFICIENT_EVIDENCE`` verdict or very low evidence
    completeness -> ``INSUFFICIENT_EVIDENCE``; multiple disagreeing human answers
    -> ``AMBIGUOUS``; otherwise ``ANSWERABLE``. Returns ``None`` when the record
    lacks enough signal to assign a label.
    """

    if record.verdict == VERDICT_INSUFFICIENT:
        return UNANSWERABLE
    completeness = record.evidence_completeness
    if completeness is not None and completeness <= 0.34:
        return UNANSWERABLE
    answers = [a for a in (record.human_answers or []) if a]
    distinct = {a.strip().lower() for a in answers}
    if len(distinct) >= ambiguity_threshold:
        return AMBIGUOUS
    if record.reference_answer or record.candidate_answer or record.verdict:
        return ANSWERABLE
    return None


class UncertaintyDataset(BaseFeatureDataset):
    """Torch dataset for answerability / uncertainty classification."""

    def __init__(
        self,
        records: Sequence[NOCAPBenchRecord],
        feature_source: Any,
        *,
        split: Optional[str] = None,
        max_samples: Optional[int] = None,
        require_features: bool = True,
        ambiguity_threshold: int = 2,
    ) -> None:
        super().__init__(
            records,
            feature_source,
            split=split,
            max_samples=max_samples,
            require_features=require_features,
        )
        self.ambiguity_threshold = int(ambiguity_threshold)

    def _label_fields(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        from src.ml.datasets import torch

        label = derive_answerability(record, ambiguity_threshold=self.ambiguity_threshold)
        index = ANSWERABILITY_TO_INDEX.get(label, IGNORE_INDEX) if label else IGNORE_INDEX
        return {
            "label": torch.tensor(int(index), dtype=torch.long),
            "has_label": torch.tensor(index != IGNORE_INDEX, dtype=torch.bool),
        }


__all__ = ["UncertaintyDataset", "derive_answerability"]
