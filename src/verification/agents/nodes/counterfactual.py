"""Node 16 — Counterfactual verification."""

from __future__ import annotations

from typing import Any, Dict

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import make_evidence, unavailable_update
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.evidence import STANCE_NEUTRAL


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Run counterfactual consistency analysis via the configured model."""

    model = ctx.deps.counterfactual_model
    if model is None:
        return unavailable_update(state, "counterfactual", "counterfactual_model")

    try:
        result = model.analyze(
            state.original_response or "",
            question=state.question,
            media_reference=state.media_reference or "",
        )
    except ModelNotReadyError:
        return unavailable_update(state, "counterfactual", "counterfactual_model")
    except Exception as exc:  # pragma: no cover - defensive
        return unavailable_update(state, "counterfactual", f"counterfactual_model ({exc})")

    flags = dict(state.flags)
    flags["counterfactual"] = result
    evidence = list(state.evidence)
    evidence.append(
        make_evidence(
            state,
            claim_id=None,
            evidence_type="MODEL_PREDICTION",
            source_model="counterfactual_model",
            model_version=(result or {}).get("model_version") if isinstance(result, dict) else None,
            calibrated_confidence=(result or {}).get("score") if isinstance(result, dict) else None,
            payload={"counterfactual": result},
            stance=STANCE_NEUTRAL,
        )
    )
    return {
        "flags": flags,
        "evidence": evidence,
        "trace": traced(state, "counterfactual", ran=True),
    }


__all__ = ["node"]
