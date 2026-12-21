"""Node 7 — Attribute verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_CONTRADICT, STANCE_SUPPORT


def _attribute_present(description: str, attribute: Optional[str]) -> bool:
    if not description or not attribute:
        return False
    return attribute.lower() in description.lower()


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Verify attribute claims (colour, material, size, ...) via region description."""

    claims = [c for c in state.claims if "attribute_verification" in state.routing.get(c.claim_id, [])]
    service = ctx.deps.media_understanding
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "attribute_verification", "tool budget exhausted")
            break
        if service is None:
            unavailable = True
            continue
        try:
            summary = service.describe(state.media_reference, media_type=state.media_type or "image")
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "attribute_verification", f"Attribute service failed: {exc}")
            continue
        description = ""
        if isinstance(summary, dict):
            description = str(summary.get("description") or summary.get("caption") or "")
        present = _attribute_present(description, claim.target_attribute)
        evidence.append(
            make_evidence(
                state,
                claim_id=claim.claim_id,
                evidence_type="REGION_DESCRIPTION",
                source_model="media_understanding",
                calibrated_confidence=None,
                payload={"region_description": description, "target_attribute": claim.target_attribute},
                stance=STANCE_SUPPORT if present else STANCE_CONTRADICT,
            )
        )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(
            state, ["media_understanding unavailable; attribute verification degraded."]
        )
        errors = record_error(
            state, "attribute_verification", "media_understanding unavailable", capability="media_understanding"
        )
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "attribute_verification", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
