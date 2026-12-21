"""Evidence retrieval service (scoped, claim-conditioned retrieval).

Retrieval is *internally* scoped so unrelated media can never be returned as
proof. The store is empty until evidence is indexed, so with no indexed evidence
the service returns ``[]`` rather than inventing documents.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

from src.retrieval.evidence_store import EvidenceStore
from src.retrieval.pipeline import EvidenceHit, EvidenceRetriever
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)


class RetrievalService:
    """Owns the per-process evidence store and retriever."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self._store: Optional[EvidenceStore] = None
        self._retriever: Optional[EvidenceRetriever] = None
        self.top_k = self._configured_top_k()
        self.require_same_media = self._configured_flag("require_same_media", True)
        self.rerank = self._configured_flag("rerank", True)

    # ------------------------------------------------------------------ #
    def _inference_config(self) -> Any:
        try:
            from src.utils.config import load_config

            return load_config("inference")
        except Exception:  # noqa: BLE001 - retrieval config is best-effort
            return None

    def _configured_top_k(self) -> int:
        config = self._inference_config()
        try:
            return int(config.get("retrieval.top_k", 8) or 8)
        except Exception:  # noqa: BLE001
            return 8

    def _configured_flag(self, key: str, default: bool) -> bool:
        config = self._inference_config()
        try:
            return bool(config.get(f"retrieval.{key}", default))
        except Exception:  # noqa: BLE001
            return default

    # ------------------------------------------------------------------ #
    def available(self) -> bool:
        return True

    def _ensure(self) -> EvidenceRetriever:
        if self._retriever is None:
            self._store = EvidenceStore()
            self._retriever = EvidenceRetriever(
                self._store,
                top_k=self.top_k,
                require_same_media=self.require_same_media,
                rerank_enabled=self.rerank,
            )
        return self._retriever

    def index(
        self,
        records: Sequence[Any],
        *,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> int:
        """Index evidence records, scoped to ``media_id`` / ``analysis_id``.

        Returns the number of records actually accepted (ground-truth answer
        records are dropped by the store and are never indexed).
        """

        self._ensure()
        assert self._store is not None
        try:
            return self._store.add(list(records), media_id=media_id, analysis_id=analysis_id)
        except Exception as exc:  # noqa: BLE001 - indexing must never crash the API
            _logger.warning("Evidence indexing failed: %s", exc)
            return 0

    def count(self) -> int:
        """Return the number of indexed evidence records."""

        return 0 if self._store is None else len(self._store)

    def retrieve(
        self,
        claim_text: str,
        *,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
        claim_id: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[EvidenceHit]:
        """Retrieve evidence for ``claim_text`` scoped to the given media/analysis."""

        retriever = self._ensure()
        return retriever.retrieve(
            claim_text,
            media_id=media_id,
            analysis_id=analysis_id,
            claim_id=claim_id,
            top_k=top_k,
        )

    def reset(self) -> None:
        self._store = None
        self._retriever = None


__all__ = ["RetrievalService"]
