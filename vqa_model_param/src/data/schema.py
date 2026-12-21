"""Unified claim-level dataset schema — NO-CAP-Bench.

This module is the CONTRACT between data adapters, preprocessing, feature
extraction, training and the backend. Every normalised example is a
:class:`NOCAPBenchRecord`. Records are persisted as JSONL and Parquet with the
exact field order in :data:`NOCAP_BENCH_FIELDS`.

Design rules:

* Nullable fields are allowed; missing information must be ``None``, not invented.
* ``media_reference`` for remote data holds a resolvable source identifier/URI
  rather than demanding a permanent local path.
* Raw images/videos are never embedded in tables; only metadata and references.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Iterator, List, Optional

NOCAP_BENCH_FIELDS: tuple[str, ...] = (
    "sample_id",
    "source_dataset",
    "source_version",
    "source_record_id",
    "source_split",
    "canonical_media_id",
    "media_id",
    "media_type",
    "media_reference",
    "media_access_mode",
    "media_hash",
    "image_id",
    "video_id",
    "pair_id",
    "question",
    "reference_answer",
    "human_answers",
    "candidate_answer",
    "claim_text",
    "claim_type",
    "verdict",
    "hallucination_type",
    "target_object",
    "target_attribute",
    "target_count",
    "subject",
    "predicate",
    "object",
    "bounding_boxes",
    "mask_references",
    "frame_timestamps",
    "temporal_segments",
    "annotation_source",
    "annotation_quality",
    "validation_status",
    "is_synthetic",
    "is_human_validated",
    "evidence_completeness",
    "split",
)


@dataclass
class NOCAPBenchRecord:
    """One normalised claim/QA example in NO-CAP-Bench."""

    sample_id: str
    source_dataset: str
    source_version: Optional[str] = None
    source_record_id: Optional[str] = None
    source_split: Optional[str] = None
    canonical_media_id: Optional[str] = None
    media_id: Optional[str] = None
    media_type: Optional[str] = None  # image | video
    media_reference: Optional[str] = None
    media_access_mode: Optional[str] = None  # remote | local | mount | cache
    media_hash: Optional[str] = None
    image_id: Optional[str] = None
    video_id: Optional[str] = None
    pair_id: Optional[str] = None
    question: Optional[str] = None
    reference_answer: Optional[str] = None
    human_answers: Optional[List[str]] = None
    candidate_answer: Optional[str] = None
    claim_text: Optional[str] = None
    claim_type: Optional[str] = None
    verdict: Optional[str] = None  # SUPPORTED | CONTRADICTED | INSUFFICIENT_EVIDENCE
    hallucination_type: Optional[List[str]] = None
    target_object: Optional[str] = None
    target_attribute: Optional[str] = None
    target_count: Optional[int] = None
    subject: Optional[str] = None
    predicate: Optional[str] = None
    object: Optional[str] = None
    bounding_boxes: Optional[List[dict[str, Any]]] = None
    mask_references: Optional[List[str]] = None
    frame_timestamps: Optional[List[float]] = None
    temporal_segments: Optional[List[dict[str, Any]]] = None
    annotation_source: Optional[str] = None
    annotation_quality: Optional[str] = None  # gold | silver | synthetic | unverified
    validation_status: Optional[str] = None  # VALIDATED | PENDING | REJECTED | AUTO
    is_synthetic: bool = False
    is_human_validated: bool = False
    evidence_completeness: Optional[float] = None
    split: Optional[str] = None  # train | validation | calibration | test

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "NOCAPBenchRecord":
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return NOCAP_BENCH_FIELDS


def write_bench(records: List[NOCAPBenchRecord] | Iterator[NOCAPBenchRecord], path: str | os.PathLike[str]) -> str:
    """Write records to ``path``. Format inferred from extension (jsonl|parquet)."""

    from src.utils.io import write_jsonl

    target = str(path)
    rows = [r.to_dict() if isinstance(r, NOCAPBenchRecord) else dict(r) for r in records]

    if target.endswith(".jsonl"):
        write_jsonl(target, rows)
        return target
    if target.endswith(".parquet"):
        import pandas as pd  # local import keeps pandas optional at import time

        pd.DataFrame(rows, columns=list(NOCAP_BENCH_FIELDS)).to_parquet(target, index=False)
        return target
    raise ValueError(f"Unsupported bench output format: {target}")


def read_bench(path: str | os.PathLike[str]) -> List[NOCAPBenchRecord]:
    """Read records from a ``.jsonl`` or ``.parquet`` NO-CAP-Bench file."""

    from src.utils.io import read_jsonl

    target = str(path)
    if target.endswith(".jsonl"):
        return [NOCAPBenchRecord.from_dict(row) for row in read_jsonl(target)]
    if target.endswith(".parquet"):
        import pandas as pd

        df = pd.read_parquet(target)
        return [NOCAPBenchRecord.from_dict(rec) for rec in df.to_dict(orient="records")]
    raise ValueError(f"Unsupported bench input format: {target}")
