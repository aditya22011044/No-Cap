"""NO-CAP AI — Agentic Multimodal Hallucination Detection and Verification.

Top-level source package. Sub-packages:
    data          Dataset adapters, remote access, preprocessing, unified bench.
    ml            Custom model architectures, training, features, evaluation.
    verification  Claim analysis, evidence graph, agentic verification.
    retrieval     Evidence retrieval (RAG) layer.
    utils         Cross-cutting configuration, IO, logging and validation helpers.
"""

from __future__ import annotations

import os as _os

# The verification stack is torch-only. A stray TensorFlow/Keras 3 install
# otherwise makes transformers raise a Keras-3 incompatibility on import, which
# in turn breaks `import sentence_transformers` (the text encoder). Setting this
# before any transformers import keeps the encoders loadable.
_os.environ.setdefault("USE_TF", "0")

__version__ = "0.1.0"

__all__ = ["__version__"]
