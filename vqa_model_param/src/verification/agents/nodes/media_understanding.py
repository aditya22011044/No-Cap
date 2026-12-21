"""Node 2 — Media understanding (captioning / description)."""

from __future__ import annotations

from typing import Any, Dict

from src.verification.agents.nodes import add_limitations, make_evidence, unavailable_update
from src.verification.agents.state import VerificationContext, VerificationState, traced
from src.utils.errors import ModelNotReadyError


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Produce a media summary via the configured VLM, degrading gracefully."""

    service = ctx.deps.media_understanding
    if service is None:
        return unavailable_update(state, "media_understanding", "media_understanding")

    try:
        summary = service.describe(state.media_reference, media_type=state.media_type or "image")
    except ModelNotReadyError:
        return unavailable_update(state, "media_understanding", "media_understanding")
    except Exception as exc:  # pragma: no cover - defensive
        return unavailable_update(state, "media_understanding", f"media_understanding ({exc})")

    flags = dict(state.flags)
    flags["media_summary"] = summary
    evidence = list(state.evidence)
    caption = None
    if isinstance(summary, dict):
        caption = summary.get("caption") or summary.get("description")
    if caption:
        evidence.append(
            make_evidence(
                state,
                claim_id=None,
                evidence_type="CAPTION",
                source_model="media_understanding",
                model_version=None,
                calibrated_confidence=None,
                payload={"caption": caption},
            )
        )
    return {
        "flags": flags,
        "evidence": evidence,
        "trace": traced(state, "media_understanding", has_summary=bool(summary)),
    }


__all__ = ["node"]
