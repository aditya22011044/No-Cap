"""Node 17 — Uncertainty estimation."""

from __future__ import annotations

from typing import Any, Dict

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations
from src.verification.agents.routing import evidence_sufficiency
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.taxonomy import VERDICT_INSUFFICIENT


def _heuristic_uncertainty(state: VerificationState) -> Dict[str, Any]:
    sufficiency = evidence_sufficiency(state.evidence)
    total = len(state.claims) or 1
    insufficient = sum(1 for verdict in state.verdicts.values() if verdict == VERDICT_INSUFFICIENT)
    unsupported = sum(1 for claim in state.claims if not sufficiency.get(claim.claim_id, False))
    score = min(1.0, (insufficient + unsupported) / (2 * total))
    level = "low" if score < 0.34 else "medium" if score < 0.67 else "high"
    return {
        "score": round(float(score), 6),
        "level": level,
        "method": "heuristic_evidence_sufficiency",
        "per_claim": sufficiency,
    }


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Estimate overall uncertainty, using a trained head when available."""

    model = ctx.deps.uncertainty_estimator
    flags = dict(state.flags)
    if model is None:
        flags["limitations"] = add_limitations(
            state, ["uncertainty_estimator unavailable; using heuristic uncertainty."]
        )
        return {
            "uncertainty": _heuristic_uncertainty(state),
            "flags": flags,
            "trace": traced(state, "uncertainty", method="heuristic"),
        }
    try:
        estimate = model.estimate(state.claims, state.verdicts)
    except ModelNotReadyError:
        return {
            "uncertainty": _heuristic_uncertainty(state),
            "flags": flags,
            "trace": traced(state, "uncertainty", method="heuristic", reason="model_not_ready"),
        }
    except Exception as exc:  # pragma: no cover - defensive
        flags["limitations"] = add_limitations(state, [f"Uncertainty model failed: {exc}."])
        return {
            "uncertainty": _heuristic_uncertainty(state),
            "flags": flags,
            "trace": traced(state, "uncertainty", method="heuristic", reason="model_error"),
        }
    return {
        "uncertainty": estimate,
        "flags": flags,
        "trace": traced(state, "uncertainty", method="model"),
    }


__all__ = ["node"]
