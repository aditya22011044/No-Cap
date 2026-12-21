"""Node 3 — Question premise validation (false-premise detection)."""

from __future__ import annotations

from typing import Any, Dict, List

from src.verification.agents.nodes import make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.premise import PREMISE_FALSE, check_premises


def _available_objects(state: VerificationState) -> List[str]:
    labels: List[str] = []
    for record in state.evidence:
        label = record.payload.get("label")
        if label:
            labels.append(str(label))
    return labels


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Check the question's presuppositions against available evidence."""

    if not state.question:
        return {"flags": {**state.flags, "premise": None}, "trace": traced(state, "question_premise", skipped=True)}

    result = check_premises(state.question, state.evidence, available_objects=_available_objects(state))
    flags = dict(state.flags)
    flags["premise"] = result.model_dump()
    flags["false_premise"] = result.status == PREMISE_FALSE

    evidence = list(state.evidence)
    evidence.append(
        make_evidence(
            state,
            claim_id=None,
            evidence_type="QUESTION_PREMISE",
            source_model="premise_checker",
            calibrated_confidence=1.0 if result.status == "OK" else None,
            payload={"status": result.status, "checks": [c.model_dump() for c in result.checks]},
        )
    )
    return {
        "flags": flags,
        "evidence": evidence,
        "trace": traced(state, "question_premise", status=result.status),
    }


__all__ = ["node"]
