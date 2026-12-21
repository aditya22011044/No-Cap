"""Node 19 — Hallucination classification."""

from __future__ import annotations

from typing import Any, Dict, List, Set

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.taxonomy import (
    CLAIM_ACTION,
    CLAIM_ATTRIBUTE,
    CLAIM_COUNT,
    CLAIM_GENERAL_SEMANTIC,
    CLAIM_OBJECT,
    CLAIM_RELATIONSHIP,
    CLAIM_SPATIAL,
    CLAIM_TEMPORAL,
    HALLUCINATION_CATEGORIES,
    VERDICT_CONTRADICTED,
)

#: claim_type -> hallucination category (labels overlap by design in the taxonomy).
_TYPE_TO_CATEGORY = {
    CLAIM_OBJECT: "OBJECT",
    CLAIM_ATTRIBUTE: "ATTRIBUTE",
    CLAIM_COUNT: "COUNT",
    CLAIM_SPATIAL: "SPATIAL",
    CLAIM_RELATIONSHIP: "RELATIONSHIP",
    CLAIM_ACTION: "ACTION",
    CLAIM_TEMPORAL: "TEMPORAL",
    CLAIM_GENERAL_SEMANTIC: "GENERAL_SEMANTIC",
}


def _heuristic_categories(state: VerificationState) -> List[str]:
    categories: Set[str] = set()
    for claim in state.claims:
        if state.verdicts.get(claim.claim_id) != VERDICT_CONTRADICTED:
            continue
        categories.add(_TYPE_TO_CATEGORY.get(claim.claim_type, "GENERAL_SEMANTIC"))
    if state.flags.get("false_premise"):
        categories.add("FALSE_PREMISE")
    fusion = state.flags.get("fusion", {})
    for result in fusion.values():
        if isinstance(result, dict) and result.get("background_only") and result.get("verdict") == VERDICT_CONTRADICTED:
            categories.add("GROUNDING_HALLUCINATION")
    return sorted(category for category in categories if category in HALLUCINATION_CATEGORIES)


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Assign hallucination categories to contradicted claims."""

    model = ctx.deps.hallucination_classifier
    flags = dict(state.flags)
    categories: List[str] = []

    if model is None:
        flags["limitations"] = add_limitations(
            state, ["hallucination_classifier unavailable; using deterministic category mapping."]
        )
        categories = _heuristic_categories(state)
        method = "heuristic"
    else:
        method = "model"
        for claim in state.claims:
            if state.verdicts.get(claim.claim_id) != VERDICT_CONTRADICTED:
                continue
            probabilities = (state.flags.get("fusion", {}).get(claim.claim_id) or {}).get("probabilities", {})
            try:
                result = model.classify(claim, probabilities)
            except ModelNotReadyError:
                categories.extend(_heuristic_categories(state))
                method = "heuristic"
                break
            except Exception as exc:  # pragma: no cover - defensive
                flags["limitations"] = add_limitations(state, [f"Hallucination model failed: {exc}."])
                method = "heuristic"
                break
            for category in (result or {}).get("categories", []):
                if category in HALLUCINATION_CATEGORIES and category not in categories:
                    categories.append(category)
        if not categories and method == "model":
            categories = _heuristic_categories(state)

    return {
        "hallucination_categories": categories,
        "flags": flags,
        "trace": traced(state, "hallucination_classification", method=method, categories=len(categories)),
    }


__all__ = ["node"]
