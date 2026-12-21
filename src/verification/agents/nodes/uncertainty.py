"""Node 17 — Uncertainty estimation."""

from __future__ import annotations

from typing import Any, Dict

from src.utils.errors import ModelNotReadyError
from src.verification.agents.features import build_image_features
from src.verification.agents.nodes import add_limitations
from src.verification.agents.routing import evidence_sufficiency
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.verification.taxonomy import VERDICT_INSUFFICIENT

#: answerability label -> (uncertainty score, uncertainty level)
_ANSWERABILITY_TO_UNCERTAINTY = {
    "ANSWERABLE": (0.0, "low"),
    "AMBIGUOUS": (0.5, "medium"),
    "INSUFFICIENT_EVIDENCE": (1.0, "high"),
}


def _model_uncertainty(state: VerificationState, model: Any) -> Dict[str, Any]:
    """Run the trained head on assembled features and normalise its output."""

    claim_text = state.claims[0].text if state.claims else None
    features = build_image_features(
        state.media_reference, texts=[state.question, state.candidate_answer, claim_text]
    )
    result = model.predict(features)
    answerability = (result.get("answerability") or ["AMBIGUOUS"])[0]
    confidence = float((result.get("confidence") or [0.0])[0])
    probabilities = (result.get("probabilities") or [])[0]
    score, level = _ANSWERABILITY_TO_UNCERTAINTY.get(answerability, (0.5, "medium"))
    return {
        "score": round(float(score), 6),
        "level": level,
        "method": "uncertainty_classifier",
        "answerability": answerability,
        "confidence": confidence,
        "probabilities": probabilities,
        "model_version": result.get("model_version"),
    }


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
        estimate = _model_uncertainty(state, model)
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
