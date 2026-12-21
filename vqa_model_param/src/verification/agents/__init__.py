"""Agentic verification subpackage.

Exposes the LangGraph-compatible verification graph together with the pure-Python
fallback executor. The graph is dependency-injected through
:class:`~src.verification.agents.state.VerificationDeps` so that missing models
produce an *insufficient-evidence* outcome instead of fabricated results.
"""

from __future__ import annotations

from src.verification.agents.graph import (
    NODE_SEQUENCE,
    CompiledGraph,
    build_graph,
    make_context,
    run_pipeline,
)
from src.verification.agents.state import (
    CAPABILITY_NAMES,
    VerificationContext,
    VerificationDeps,
    VerificationState,
)

__all__ = [
    "CompiledGraph",
    "build_graph",
    "run_pipeline",
    "make_context",
    "NODE_SEQUENCE",
    "VerificationDeps",
    "VerificationState",
    "VerificationContext",
    "CAPABILITY_NAMES",
]
