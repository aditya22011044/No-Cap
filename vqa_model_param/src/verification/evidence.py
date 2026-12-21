"""Evidence graph: the linkage between claims, media and verified evidence.

:class:`EvidenceGraph` links Analysis -> Media -> Atomic claim -> Retrieved
evidence -> Detected object -> Bounding box -> Segmentation mask -> Model
prediction -> Factual verdict -> Corrected claim, and can be serialised for
frontend visualisation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from src.utils.logging_utils import get_logger
from src.verification.taxonomy import EVIDENCE_TYPES

_logger = get_logger(__name__)

# Stance constants used inside EvidenceRecord.payload["stance"].
STANCE_SUPPORT = "support"
STANCE_CONTRADICT = "contradict"
STANCE_NEUTRAL = "neutral"

# Evidence classification for fusion.
EVIDENCE_CLASS_VISUAL = "visual"
EVIDENCE_CLASS_BACKGROUND = "background"

DIRECT_VISUAL_TYPES = frozenset(
    {
        "DETECTION",
        "SEGMENTATION",
        "IMAGE_TEXT_SIM",
        "SCENE_GRAPH_TRIPLET",
        "REGION_DESCRIPTION",
        "VIDEO_FRAME",
    }
)


class EvidenceRecord(BaseModel):
    """One piece of verification evidence attached to a claim and media item."""

    evidence_id: str
    analysis_id: Optional[str] = None
    claim_id: Optional[str] = None
    media_id: Optional[str] = None
    evidence_type: str
    source_model: Optional[str] = None
    model_version: Optional[str] = None
    coordinates: Optional[List[float]] = None  # bounding box [x1, y1, x2, y2]
    timestamps: Optional[List[float]] = None  # video timestamps (seconds)
    raw_score: Optional[float] = None
    calibrated_confidence: Optional[float] = None
    artifact_reference: Optional[str] = None
    limitations: List[str] = Field(default_factory=list)
    payload: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("evidence_type")
    @classmethod
    def _validate_evidence_type(cls, value: str) -> str:
        if value not in EVIDENCE_TYPES:
            raise ValueError(f"evidence_type must be one of {EVIDENCE_TYPES}, got {value!r}.")
        return value

    @property
    def stance(self) -> str:
        return str(self.payload.get("stance", STANCE_NEUTRAL))

    @property
    def evidence_class(self) -> str:
        if self.evidence_type in DIRECT_VISUAL_TYPES:
            return EVIDENCE_CLASS_VISUAL
        return str(self.payload.get("evidence_class", EVIDENCE_CLASS_BACKGROUND))

    def to_dict(self) -> Dict[str, Any]:
        return self.model_dump()


def _node(node_id: str, kind: str, label: str, **extra: Any) -> Dict[str, Any]:
    node = {"id": node_id, "kind": kind, "label": label}
    node.update(extra)
    return node


class EvidenceGraph:
    """In-memory evidence graph with frontend-friendly serialisation."""

    def __init__(self, *, analysis_id: Optional[str] = None) -> None:
        self.analysis_id = analysis_id
        self._records: List[EvidenceRecord] = []
        self._media_ids: List[str] = []
        self._clean()

    def _clean(self) -> None:
        self._nodes: Dict[str, Dict[str, Any]] = {}
        self._edges: List[Dict[str, str]] = []

    # ------------------------------------------------------------------ #
    def add(self, record: EvidenceRecord) -> EvidenceRecord:
        """Add an evidence record to the graph, deduplicating by ``evidence_id``."""

        if any(existing.evidence_id == record.evidence_id for existing in self._records):
            return record
        self._records.append(record)
        if record.media_id and record.media_id not in self._media_ids:
            self._media_ids.append(record.media_id)
        return record

    def for_claim(self, claim_id: str) -> List[EvidenceRecord]:
        """Return all evidence records attached to ``claim_id``."""

        return [record for record in self._records if record.claim_id == claim_id]

    @property
    def records(self) -> List[EvidenceRecord]:
        return list(self._records)

    def __len__(self) -> int:
        return len(self._records)

    # ------------------------------------------------------------------ #
    def to_dict(self) -> Dict[str, Any]:
        """Serialise the graph as ``{"nodes": [...], "edges": [...]}``."""

        self._clean()
        if self.analysis_id:
            self._add_node(_node(f"analysis:{self.analysis_id}", "analysis", self.analysis_id))
        for media_id in self._media_ids:
            self._add_node(_node(f"media:{media_id}", "media", media_id))
        for record in self._records:
            self._add_record(record)
        return {"nodes": list(self._nodes.values()), "edges": list(self._edges)}

    def _add_node(self, node: Dict[str, Any]) -> None:
        self._nodes.setdefault(node["id"], node)

    def _add_edge(self, source: str, target: str, kind: str) -> None:
        edge = {"source": source, "target": target, "kind": kind}
        if edge not in self._edges:
            self._edges.append(edge)

    def _add_record(self, record: EvidenceRecord) -> None:
        claim_node = f"claim:{record.claim_id}" if record.claim_id else None
        if claim_node:
            self._add_node(_node(claim_node, "claim", str(record.claim_id)))
        ev_node = f"evidence:{record.evidence_id}"
        self._add_node(
            _node(
                ev_node,
                "evidence",
                record.evidence_type,
                evidence_type=record.evidence_type,
                confidence=record.calibrated_confidence,
                stance=record.stance,
            )
        )
        if record.media_id:
            self._add_edge(f"media:{record.media_id}", ev_node, "provides")
        if claim_node:
            self._add_edge(claim_node, ev_node, "supported_by")
        if self.analysis_id:
            self._add_edge(f"analysis:{self.analysis_id}", ev_node, "contains")

        label = record.payload.get("label") or record.payload.get("target_object")
        if label:
            obj_node = f"object:{label}"
            self._add_node(_node(obj_node, "object", str(label)))
            self._add_edge(ev_node, obj_node, "detects")
        if record.coordinates:
            box_node = f"box:{record.evidence_id}"
            self._add_node(_node(box_node, "box", "bbox", coordinates=record.coordinates))
            self._add_edge(ev_node, box_node, "localises")
        if record.evidence_type == "SEGMENTATION" and record.artifact_reference:
            mask_node = f"mask:{record.evidence_id}"
            self._add_node(_node(mask_node, "mask", "mask", artifact=record.artifact_reference))
            self._add_edge(ev_node, mask_node, "segments")
        if record.source_model:
            pred_node = f"prediction:{record.source_model}:{record.evidence_id}"
            self._add_node(
                _node(pred_node, "model_prediction", record.source_model, version=record.model_version)
            )
            self._add_edge(ev_node, pred_node, "produced_by")


__all__ = [
    "EvidenceRecord",
    "EvidenceGraph",
    "STANCE_SUPPORT",
    "STANCE_CONTRADICT",
    "STANCE_NEUTRAL",
    "EVIDENCE_CLASS_VISUAL",
    "EVIDENCE_CLASS_BACKGROUND",
    "DIRECT_VISUAL_TYPES",
]
