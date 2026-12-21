"""Retrieval subsystem: embedders, vector index, evidence store and pipeline."""

from __future__ import annotations

from src.retrieval.embedder import (
    CLIPEmbedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    create_text_embedder,
)
from src.retrieval.evidence_store import EvidenceStore, build_evidence_index
from src.retrieval.index import FaissIndex, NumpyIndex, create_index
from src.retrieval.pipeline import EvidenceHit, EvidenceRetriever, classify_evidence
from src.retrieval.rerank import CrossEncoderReranker, lexical_score, rerank

__all__ = [
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "CLIPEmbedder",
    "create_text_embedder",
    "NumpyIndex",
    "FaissIndex",
    "create_index",
    "EvidenceStore",
    "build_evidence_index",
    "EvidenceHit",
    "EvidenceRetriever",
    "classify_evidence",
    "CrossEncoderReranker",
    "lexical_score",
    "rerank",
]
