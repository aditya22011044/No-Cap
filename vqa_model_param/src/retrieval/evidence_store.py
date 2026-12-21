"""Per-analysis evidence index.

Builds and searches an index of *verifiable* evidence so that unrelated media are
never returned as proof. Entries are always scoped by ``media_id`` and
``analysis_id``. Ground-truth benchmark answers are never indexed.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

from src.retrieval.embedder import HashingEmbedder
from src.retrieval.index import NumpyIndex, create_index
from src.utils.io import stable_hash
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_GROUND_TRUTH_FLAGS = {"reference_answer", "ground_truth_answer", "gold_answer", "ground_truth"}


def _as_dict(record: Any) -> Dict[str, Any]:
    if isinstance(record, dict):
        return dict(record)
    if hasattr(record, "model_dump"):
        return dict(record.model_dump())
    if hasattr(record, "to_dict"):
        return dict(record.to_dict())
    if hasattr(record, "__dict__"):
        return dict(vars(record))
    return {"text": str(record)}


def describe_evidence(record: Dict[str, Any]) -> str:
    """Return a stable text description used both for embedding and lexical scoring."""

    payload = record.get("payload") or {}
    parts: List[str] = []
    for key in (
        "text",
        "description",
        "label",
        "region_description",
        "caption",
        "title",
        "content",
    ):
        value = record.get(key) or payload.get(key)
        if value:
            parts.append(str(value))
    triplet = payload.get("triplet") or record.get("triplet")
    if isinstance(triplet, (list, tuple)) and len(triplet) == 3:
        parts.append(" ".join(str(t) for t in triplet))
    evidence_type = record.get("evidence_type")
    if evidence_type:
        parts.append(str(evidence_type).replace("_", " ").lower())
    if not parts:
        parts.append(str(record.get("evidence_id", "evidence")))
    return " | ".join(parts)


def iter_indexable(records: Iterable[Any]) -> List[Dict[str, Any]]:
    """Filter out ground-truth answers and normalise records to plain dicts."""

    indexable: List[Dict[str, Any]] = []
    for record in records:
        data = _as_dict(record)
        if any(data.get(flag) for flag in _GROUND_TRUTH_FLAGS):
            continue
        indexable.append(data)
    return indexable


class EvidenceStore:
    """Embed + index evidence records, partitioned by ``media_id`` / ``analysis_id``."""

    def __init__(
        self,
        embedder: Optional[Any] = None,
        *,
        backend: str = "numpy",
        dim: Optional[int] = None,
    ) -> None:
        self.embedder = embedder or HashingEmbedder(dim=dim or 256)
        self.dim = dim or int(getattr(self.embedder, "dim", 256))
        self._index: Any = None
        self._backend = backend
        self._entries: Dict[str, Dict[str, Any]] = {}

    def _ensure_index(self) -> Any:
        if self._index is None:
            try:
                self._index = create_index(self._backend, self.dim)
            except Exception as exc:  # pragma: no cover - backend feature detection
                _logger.warning("Falling back to numpy index: %s", exc)
                self._index = NumpyIndex(self.dim)
        return self._index

    def add(
        self,
        records: Iterable[Any],
        *,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> int:
        """Add evidence records scoped to ``media_id`` / ``analysis_id``. Returns count."""

        batch = iter_indexable(records)
        if not batch:
            return 0
        texts: List[str] = []
        ids: List[str] = []
        metadatas: List[Dict[str, Any]] = []
        for record in batch:
            evidence_id = str(
                record.get("evidence_id")
                or stable_hash(
                    {
                        "media_id": media_id,
                        "analysis_id": analysis_id,
                        "type": record.get("evidence_type"),
                        "text": describe_evidence(record),
                    }
                )[:16]
            )
            record.setdefault("evidence_id", evidence_id)
            record["media_id"] = media_id or record.get("media_id")
            record["analysis_id"] = analysis_id or record.get("analysis_id")
            texts.append(describe_evidence(record))
            ids.append(evidence_id)
            metadatas.append(
                {
                    "evidence_id": evidence_id,
                    "media_id": record.get("media_id"),
                    "analysis_id": record.get("analysis_id"),
                    "evidence_type": record.get("evidence_type"),
                    "claim_id": record.get("claim_id"),
                }
            )
            self._entries[evidence_id] = record
        vectors = self.embedder.encode_text(texts)
        self._ensure_index().add(ids, vectors, metadatas)
        return len(ids)

    def search(
        self,
        query: str,
        *,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
        top_k: int = 8,
    ) -> List[Dict[str, Any]]:
        """Return scored evidence dicts filtered strictly by media/analysis scope."""

        if self._index is None or not len(self._index):  # type: ignore[arg-type]
            return []
        filters: Dict[str, Any] = {}
        if media_id is not None:
            filters["media_id"] = media_id
        if analysis_id is not None:
            filters["analysis_id"] = analysis_id
        query_vector = self.embedder.encode_text([query])[0]
        hits = self._ensure_index().search(query_vector, top_k=top_k, filters=filters or None)
        results: List[Dict[str, Any]] = []
        for evidence_id, score, meta in hits:
            entry = dict(self._entries.get(evidence_id, {}))
            entry["score"] = float(score)
            entry["provenance"] = dict(meta)
            results.append(entry)
        return results

    def __len__(self) -> int:
        return len(self._entries)


def build_evidence_index(
    records: Iterable[Any],
    *,
    media_id: Optional[str] = None,
    analysis_id: Optional[str] = None,
    embedder: Optional[Any] = None,
    backend: str = "numpy",
    dim: Optional[int] = None,
) -> EvidenceStore:
    """Convenience constructor that builds and populates an :class:`EvidenceStore`."""

    store = EvidenceStore(embedder=embedder, backend=backend, dim=dim)
    store.add(records, media_id=media_id, analysis_id=analysis_id)
    return store


__all__ = ["EvidenceStore", "build_evidence_index", "describe_evidence", "iter_indexable"]
