"""End-to-end evidence retrieval pipeline: claim -> embed -> scope -> rerank."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.retrieval.embedder import HashingEmbedder
from src.retrieval.evidence_store import EvidenceStore, describe_evidence
from src.retrieval.rerank import rerank
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

# Evidence types that constitute *direct visual* evidence (vs background knowledge).
DIRECT_VISUAL_TYPES = frozenset(
    {
        "DETECTION",
        "SEGMENTATION",
        "IMAGE_TEXT_SIM",
        "SCENE_GRAPH_TRIPLET",
        "REGION_DESCRIPTION",
        "VIDEO_FRAME",
        "CAPTION",
    }
)
BACKGROUND_TYPES = frozenset({"RETRIEVED_DOCUMENT", "ANNOTATION", "CALIBRATION"})


class EvidenceHit(BaseModel):
    """A single retrieved evidence item with provenance and scope."""

    evidence_id: str
    text: str
    evidence_type: Optional[str] = None
    score: float = 0.0
    retrieval_score: Optional[float] = None
    lexical_score: Optional[float] = None
    evidence_class: str = "background"  # visual | background
    media_id: Optional[str] = None
    analysis_id: Optional[str] = None
    claim_id: Optional[str] = None
    coordinates: Optional[List[float]] = None
    timestamps: Optional[List[float]] = None
    provenance: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)


def classify_evidence(evidence_type: Optional[str]) -> str:
    """Return ``visual`` for direct visual evidence, else ``background``."""

    if evidence_type and evidence_type in DIRECT_VISUAL_TYPES:
        return "visual"
    return "background"


class EvidenceRetriever:
    """Claim-conditioned retrieval over a scoped :class:`EvidenceStore`."""

    def __init__(
        self,
        store: EvidenceStore,
        *,
        embedder: Optional[Any] = None,
        top_k: int = 8,
        require_same_media: bool = True,
        rerank_enabled: bool = True,
        lexical_weight: float = 0.2,
        cross_encoder: Optional[Any] = None,
    ) -> None:
        self.store = store
        self.embedder = embedder or store.embedder or HashingEmbedder()
        self.top_k = int(top_k)
        self.require_same_media = bool(require_same_media)
        self.rerank_enabled = bool(rerank_enabled)
        self.lexical_weight = float(lexical_weight)
        self.cross_encoder = cross_encoder

    def retrieve(
        self,
        claim_text: str,
        *,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
        claim_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[EvidenceHit]:
        """Retrieve evidence for ``claim_text`` scoped to a single media/analysis.

        When ``require_same_media`` is set, a missing ``media_id`` yields no
        results (unrelated media must never be returned as proof).
        """

        if self.require_same_media and not media_id:
            _logger.warning("Retrieval blocked: require_same_media but no media_id supplied.")
            return []

        k = int(top_k or self.top_k)
        raw = self.store.search(claim_text, media_id=media_id, analysis_id=analysis_id, top_k=max(k * 2, k))
        if not raw:
            return []
        if self.rerank_enabled:
            raw = rerank(
                claim_text,
                raw,
                lexical_weight=self.lexical_weight,
                cross_encoder=self.cross_encoder,
                text_key="text",
                top_k=k,
            )
        hits: List[EvidenceHit] = []
        for item in raw[:k]:
            evidence_type = item.get("evidence_type")
            evidence_class = classify_evidence(evidence_type)
            limitations: List[str] = []
            if evidence_class == "background":
                limitations.append("Background knowledge, not direct visual evidence.")
            hits.append(
                EvidenceHit(
                    evidence_id=str(item.get("evidence_id")),
                    text=describe_evidence(item),
                    evidence_type=evidence_type,
                    score=float(item.get("score", 0.0)),
                    retrieval_score=item.get("retrieval_score"),
                    lexical_score=item.get("lexical_score"),
                    evidence_class=evidence_class,
                    media_id=item.get("media_id"),
                    analysis_id=item.get("analysis_id"),
                    claim_id=claim_id or item.get("claim_id"),
                    coordinates=item.get("coordinates"),
                    timestamps=item.get("timestamps"),
                    provenance=dict(item.get("provenance") or {}),
                    limitations=limitations,
                )
            )
        return hits


__all__ = [
    "EvidenceHit",
    "EvidenceRetriever",
    "classify_evidence",
    "DIRECT_VISUAL_TYPES",
    "BACKGROUND_TYPES",
]
