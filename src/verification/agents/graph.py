"""LangGraph orchestration with a dependency-free fallback executor.

``build_graph(deps)`` returns a compiled graph when ``langgraph`` is installed;
otherwise it returns a pure-Python :class:`CompiledGraph` that runs
:func:`run_pipeline`. Both paths execute the same node sequence with bounded
correction loops, so the system is fully testable without LangGraph.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from src.utils.config import Config
from src.utils.logging_utils import get_logger
from src.verification.agents.nodes import (
    attribute_verification,
    claim_extraction,
    claim_routing,
    claim_verification,
    correction as correction_node,
    counterfactual,
    counting,
    evidence_fusion,
    evidence_retrieval,
    grounding,
    hallucination_classification,
    input_validation,
    media_understanding,
    object_verification,
    question_premise,
    relationship_verification,
    report_generation,
    reverification,
    segmentation,
    spatial_reasoning,
    temporal_verification,
    uncertainty,
    video_action,
)
from src.verification.agents.state import (
    VerificationContext,
    VerificationDeps,
    VerificationState,
)
from src.verification.claims import ClaimExtractor

_logger = get_logger(__name__)

# Ordered conceptual agents (node name -> module).
NODE_SEQUENCE: List[Tuple[str, Any]] = [
    ("input_validation", input_validation),
    ("media_understanding", media_understanding),
    ("question_premise", question_premise),
    ("claim_extraction", claim_extraction),
    ("claim_routing", claim_routing),
    ("object_verification", object_verification),
    ("attribute_verification", attribute_verification),
    ("counting", counting),
    ("spatial_reasoning", spatial_reasoning),
    ("relationship_verification", relationship_verification),
    ("grounding", grounding),
    ("segmentation", segmentation),
    ("video_action", video_action),
    ("temporal_verification", temporal_verification),
    ("evidence_retrieval", evidence_retrieval),
    ("claim_verification", claim_verification),
    ("counterfactual", counterfactual),
    ("uncertainty", uncertainty),
    ("evidence_fusion", evidence_fusion),
    ("hallucination_classification", hallucination_classification),
]

_CORRECTION_NODE = correction_node
_REVERIFICATION_NODE = reverification
_REPORT_NODE = report_generation


def make_context(
    deps: VerificationDeps,
    *,
    config: Optional[Config] = None,
    claim_extractor: Optional[ClaimExtractor] = None,
) -> VerificationContext:
    """Build a :class:`VerificationContext` from dependencies and config."""

    return VerificationContext(
        deps=deps,
        config=config,
        claim_extractor=claim_extractor or ClaimExtractor(),
    )


def _apply(state: VerificationState, fn: Callable[..., Dict[str, Any]], ctx: VerificationContext) -> VerificationState:
    update = fn(state, ctx) or {}
    if not update:
        return state
    return state.model_copy(update=update)


def run_pipeline(
    state: VerificationState,
    deps: VerificationDeps,
    *,
    config: Optional[Config] = None,
    claim_extractor: Optional[ClaimExtractor] = None,
    context: Optional[VerificationContext] = None,
) -> VerificationState:
    """Pure-Python executor for the full verification pipeline."""

    ctx = context or make_context(deps, config=config, claim_extractor=claim_extractor)

    for name, module in NODE_SEQUENCE:
        state = _apply(state, module.node, ctx)

    max_loops = max(1, int(ctx.get("runtime.max_correction_loops", 2)))
    for _ in range(max_loops):
        state = _apply(state, _CORRECTION_NODE.node, ctx)
        state = _apply(state, _REVERIFICATION_NODE.node, ctx)
        correction = state.flags.get("correction") or {}
        if state.reverification and state.reverification.get("passes"):
            break
        if not correction.get("changed"):
            break

    state = _apply(state, _REPORT_NODE.node, ctx)
    return state


def _should_loop(state: VerificationState, max_loops: int) -> bool:
    correction = state.flags.get("correction") or {}
    reverification = state.reverification or {}
    loops = int(correction.get("loops", 1) or 1)
    return bool(correction.get("changed")) and not reverification.get("passes") and loops < max_loops


def _build_langgraph(ctx: VerificationContext) -> Optional[Any]:
    """Attempt to compile a real LangGraph; return ``None`` on any failure."""

    try:
        from langgraph.graph import END, StateGraph  # type: ignore

        try:
            from langgraph.graph import START  # type: ignore
        except Exception:  # pragma: no cover - older langgraph
            START = None
    except Exception:
        return None

    try:
        from typing import TypedDict

        class _GraphState(TypedDict, total=False):
            analysis_id: str
            media_reference: Optional[str]
            media_type: Optional[str]
            media_id: Optional[str]
            question: Optional[str]
            candidate_answer: Optional[str]
            original_response: Optional[str]
            claims: Any
            evidence: Any
            routing: Any
            verdicts: Any
            hallucination_categories: Any
            uncertainty: Any
            corrected_response: Optional[str]
            reverification: Any
            premise: Any
            media_understanding: Any
            tool_calls: int
            max_tool_calls: int
            correction_loops: int
            trace: Any
            errors: Any
            limitations: Any
            flags: Any

        def _wrap(fn: Callable[..., Dict[str, Any]]) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
            def _run(data: Dict[str, Any]) -> Dict[str, Any]:
                current = VerificationState.model_validate(data)
                return fn(current, ctx) or {}

            return _run

        builder = StateGraph(_GraphState)
        for name, module in NODE_SEQUENCE:
            builder.add_node(name, _wrap(module.node))
        builder.add_node("correction", _wrap(_CORRECTION_NODE.node))
        builder.add_node("reverification", _wrap(_REVERIFICATION_NODE.node))
        builder.add_node("report_generation", _wrap(_REPORT_NODE.node))

        chain = [name for name, _ in NODE_SEQUENCE]
        if START is not None:
            builder.add_edge(START, chain[0])
        else:  # pragma: no cover - older langgraph
            builder.set_entry_point(chain[0])
        for first, second in zip(chain, chain[1:]):
            builder.add_edge(first, second)
        builder.add_edge("hallucination_classification", "correction")
        builder.add_edge("correction", "reverification")
        max_loops = max(1, int(ctx.get("runtime.max_correction_loops", 2)))
        builder.add_conditional_edges(
            "reverification",
            lambda data: "correction" if _should_loop(VerificationState.model_validate(data), max_loops) else "report_generation",
            {"correction": "correction", "report_generation": "report_generation"},
        )
        builder.add_edge("report_generation", END)
        return builder.compile()
    except Exception as exc:  # pragma: no cover - defensive; fall back to run_pipeline
        _logger.warning("LangGraph build failed, using pure-Python executor: %s", exc)
        return None


class CompiledGraph:
    """Executor facade that works with or without LangGraph installed."""

    def __init__(
        self,
        deps: VerificationDeps,
        *,
        config: Optional[Config] = None,
        claim_extractor: Optional[ClaimExtractor] = None,
        compiled: Optional[Any] = None,
        context: Optional[VerificationContext] = None,
    ) -> None:
        self.deps = deps
        self.config = config
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.context = context or make_context(deps, config=config, claim_extractor=self.claim_extractor)
        self.compiled = compiled
        self.uses_langgraph = compiled is not None

    def invoke(self, state: VerificationState | Dict[str, Any]) -> VerificationState:
        """Execute the pipeline for ``state`` and return the final state."""

        if isinstance(state, dict):
            state = VerificationState.from_dict(state)
        if self.compiled is not None:
            try:
                result = self.compiled.invoke(state.to_dict())
                return VerificationState.from_dict(result)
            except Exception as exc:  # pragma: no cover - runtime fallback
                _logger.warning("LangGraph execution failed, falling back: %s", exc)
        return run_pipeline(state, self.deps, context=self.context)


def build_graph(
    deps: VerificationDeps,
    *,
    config: Optional[Config] = None,
    claim_extractor: Optional[ClaimExtractor] = None,
) -> CompiledGraph:
    """Build the verification graph, preferring LangGraph when available."""

    ctx = make_context(deps, config=config, claim_extractor=claim_extractor)
    compiled = _build_langgraph(ctx)
    return CompiledGraph(
        deps,
        config=config,
        claim_extractor=claim_extractor,
        compiled=compiled,
        context=ctx,
    )


__all__ = ["NODE_SEQUENCE", "build_graph", "run_pipeline", "CompiledGraph", "make_context"]
