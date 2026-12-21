"""Optional lexical + cross-encoder reranking of retrieved evidence."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")


def _tokens(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def lexical_score(query: str, text: str) -> float:
    """Token-overlap (Jaccard-like) relevance in ``[0, 1]``."""

    q = set(_tokens(query))
    t = set(_tokens(text))
    if not q or not t:
        return 0.0
    overlap = len(q & t)
    return overlap / len(q)


class CrossEncoderReranker:
    """sentence-transformers cross-encoder, imported lazily on first use."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: Any = None

    def _ensure(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # type: ignore
        except Exception:  # pragma: no cover - optional dependency
            return None
        self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, texts: Sequence[str]) -> List[float]:
        model = self._ensure()
        if model is None:
            return [lexical_score(query, text) for text in texts]
        pairs = [[query, text] for text in texts]
        return [float(s) for s in model.predict(pairs)]


def rerank(
    query: str,
    candidates: Sequence[Dict[str, Any]],
    *,
    lexical_weight: float = 0.2,
    cross_encoder: Optional[Any] = None,
    text_key: str = "text",
    score_key: str = "score",
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Blend retrieval scores with lexical (and optional cross-encoder) signals."""

    weight = max(0.0, min(1.0, float(lexical_weight)))
    texts = [str(c.get(text_key) or c.get("description") or c.get("label") or "") for c in candidates]

    ce_scores: Optional[List[float]] = None
    if cross_encoder is not None:
        try:
            ce_scores = list(cross_encoder.score(query, texts))
        except Exception as exc:  # pragma: no cover - optional dependency
            _logger.warning("Cross-encoder rerank failed, using lexical only: %s", exc)
            ce_scores = None

    reranked: List[Dict[str, Any]] = []
    for i, candidate in enumerate(candidates):
        base = float(candidate.get(score_key, 0.0) or 0.0)
        lexical = lexical_score(query, texts[i])
        blended = (1.0 - weight) * base + weight * lexical
        if ce_scores is not None:
            blended = 0.5 * blended + 0.5 * ce_scores[i]
        enriched = dict(candidate)
        enriched["retrieval_score"] = base
        enriched["lexical_score"] = lexical
        enriched["score"] = blended
        reranked.append(enriched)

    reranked.sort(key=lambda item: float(item.get("score", 0.0)), reverse=True)
    if top_k is not None:
        return reranked[: max(0, top_k)]
    return reranked


__all__ = ["lexical_score", "rerank", "CrossEncoderReranker"]
