"""Conditional claim routing, tool-budget and evidence-sufficiency checks.

Each claim is routed ONLY to the tools relevant to its ``claim_type``. The router
also enforces the maximum tool-call budget from the runtime config.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from src.utils.logging_utils import get_logger
from src.verification.agents.state import VerificationState
from src.verification.claims import Claim
from src.verification.evidence import EVIDENCE_CLASS_VISUAL, EvidenceRecord
from src.verification.taxonomy import (
    CLAIM_ACTION,
    CLAIM_ATTRIBUTE,
    CLAIM_COUNT,
    CLAIM_GENERAL_SEMANTIC,
    CLAIM_OBJECT,
    CLAIM_RELATIONSHIP,
    CLAIM_SPATIAL,
    CLAIM_TEMPORAL,
    CLAIM_TEXT,
)

_logger = get_logger(__name__)

# Node names in the graph (see agents/nodes).
NODE_OBJECT = "object_verification"
NODE_ATTRIBUTE = "attribute_verification"
NODE_COUNT = "counting"
NODE_SPATIAL = "spatial_reasoning"
NODE_RELATIONSHIP = "relationship_verification"
NODE_GROUNDING = "grounding"
NODE_SEGMENTATION = "segmentation"
NODE_VIDEO_ACTION = "video_action"
NODE_TEMPORAL = "temporal_verification"
NODE_RETRIEVAL = "evidence_retrieval"

#: claim_type -> ordered list of verification nodes to invoke.
CLAIM_ROUTING: Dict[str, List[str]] = {
    CLAIM_OBJECT: [NODE_OBJECT, NODE_GROUNDING, NODE_RETRIEVAL],
    CLAIM_ATTRIBUTE: [NODE_ATTRIBUTE, NODE_OBJECT, NODE_RETRIEVAL],
    CLAIM_COUNT: [NODE_COUNT, NODE_OBJECT, NODE_RETRIEVAL],
    CLAIM_SPATIAL: [NODE_SPATIAL, NODE_OBJECT, NODE_RETRIEVAL],
    CLAIM_RELATIONSHIP: [NODE_RELATIONSHIP, NODE_OBJECT, NODE_RETRIEVAL],
    CLAIM_ACTION: [NODE_VIDEO_ACTION, NODE_OBJECT, NODE_RETRIEVAL],
    CLAIM_TEMPORAL: [NODE_TEMPORAL, NODE_VIDEO_ACTION, NODE_RETRIEVAL],
    CLAIM_TEXT: [NODE_ATTRIBUTE, NODE_GROUNDING, NODE_RETRIEVAL],
    CLAIM_GENERAL_SEMANTIC: [NODE_OBJECT, NODE_RETRIEVAL],
}

_IMAGE_ONLY_NODES = frozenset({NODE_VIDEO_ACTION, NODE_TEMPORAL})


def select_nodes(claim: Claim, *, media_type: Optional[str] = None) -> List[str]:
    """Return the verification nodes relevant to ``claim`` (image/video aware)."""

    nodes = list(CLAIM_ROUTING.get(claim.claim_type, [NODE_OBJECT, NODE_RETRIEVAL]))
    if media_type != "video":
        nodes = [node for node in nodes if node not in _IMAGE_ONLY_NODES]
    return nodes


def build_routing(claims: Sequence[Claim], *, media_type: Optional[str] = None) -> Dict[str, List[str]]:
    """Build a ``claim_id -> [nodes]`` routing table."""

    return {claim.claim_id: select_nodes(claim, media_type=media_type) for claim in claims}


def budget_remaining(state: VerificationState) -> int:
    """Remaining tool-call budget (never negative)."""

    return max(0, state.max_tool_calls - state.tool_calls)


def within_budget(state: VerificationState, cost: int = 1) -> bool:
    """Whether ``cost`` more tool calls fit within the budget."""

    return budget_remaining(state) >= cost


def consume(state: VerificationState, node: str, cost: int = 1) -> Dict[str, object]:
    """Return a partial state update that consumes tool-call budget and traces the call."""

    if not within_budget(state, cost):
        return {
            "tool_calls": state.tool_calls,
            "trace": list(state.trace)
            + [{"node": node, "skipped": True, "reason": "tool_budget_exhausted"}],
        }
    trace = list(state.trace)
    trace.append({"node": node, "tool_calls": cost})
    return {"tool_calls": state.tool_calls + cost, "trace": trace}


def evidence_sufficiency(
    evidence: Sequence[EvidenceRecord],
    *,
    min_visual: int = 1,
    min_background: int = 2,
) -> Dict[str, bool]:
    """Report, per ``claim_id``, whether enough evidence exists to decide it."""

    per_claim_visual: Dict[str, int] = {}
    per_claim_background: Dict[str, int] = {}
    for record in evidence:
        key = record.claim_id or "__unassigned__"
        if record.evidence_class == EVIDENCE_CLASS_VISUAL:
            per_claim_visual[key] = per_claim_visual.get(key, 0) + 1
        else:
            per_claim_background[key] = per_claim_background.get(key, 0) + 1
    keys = set(per_claim_visual) | set(per_claim_background)
    return {
        key: (per_claim_visual.get(key, 0) >= min_visual or per_claim_background.get(key, 0) >= min_background)
        for key in keys
    }


__all__ = [
    "CLAIM_ROUTING",
    "select_nodes",
    "build_routing",
    "budget_remaining",
    "within_budget",
    "consume",
    "evidence_sufficiency",
    "NODE_OBJECT",
    "NODE_ATTRIBUTE",
    "NODE_COUNT",
    "NODE_SPATIAL",
    "NODE_RELATIONSHIP",
    "NODE_GROUNDING",
    "NODE_SEGMENTATION",
    "NODE_VIDEO_ACTION",
    "NODE_TEMPORAL",
    "NODE_RETRIEVAL",
]
