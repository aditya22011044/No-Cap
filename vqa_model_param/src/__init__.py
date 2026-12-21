"""NO-CAP AI — Agentic Multimodal Hallucination Detection and Verification.

Top-level source package. Sub-packages:
    data          Dataset adapters, remote access, preprocessing, unified bench.
    ml            Custom model architectures, training, features, evaluation.
    verification  Claim analysis, evidence graph, agentic verification.
    retrieval     Evidence retrieval (RAG) layer.
    utils         Cross-cutting configuration, IO, logging and validation helpers.
"""

from __future__ import annotations

__version__ = "0.1.0"

__all__ = ["__version__"]
