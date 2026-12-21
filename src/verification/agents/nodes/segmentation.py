"""Node 12 — Segmentation."""

from __future__ import annotations

from typing import Any, Dict, List

from src.utils.errors import ModelNotReadyError
from src.verification.agents.nodes import add_limitations, make_evidence
from src.verification.agents.state import VerificationContext, VerificationState, record_error, traced
from src.verification.evidence import STANCE_NEUTRAL


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Produce segmentation masks as structural evidence for object/grounding claims."""

    claims = [
        c
        for c in state.claims
        if "segmentation" in state.routing.get(c.claim_id, []) or "grounding" in state.routing.get(c.claim_id, [])
    ]
    segmenter = ctx.deps.segmenter
    evidence = list(state.evidence)
    errors = list(state.errors)
    tool_calls = state.tool_calls
    unavailable = False
    done: List[str] = []
    max_masks = int(ctx.get("segmentation.max_masks", 20))

    for claim in claims:
        if tool_calls >= state.max_tool_calls:
            errors = record_error(state, "segmentation", "tool budget exhausted")
            break
        if segmenter is None:
            unavailable = True
            continue
        boxes = [r.coordinates for r in state.evidence if r.claim_id == claim.claim_id and r.coordinates]
        try:
            masks = segmenter.segment(state.media_reference, boxes=boxes or None, max_masks=max_masks)
        except ModelNotReadyError:
            unavailable = True
            continue
        except Exception as exc:  # pragma: no cover - defensive
            errors = record_error(state, "segmentation", f"Segmentation failed: {exc}")
            continue
        for mask in masks or []:
            if not isinstance(mask, dict):
                continue
            score = mask.get("score", mask.get("iou"))
            evidence.append(
                make_evidence(
                    state,
                    claim_id=claim.claim_id,
                    evidence_type="SEGMENTATION",
                    source_model="segmenter",
                    coordinates=mask.get("box") if isinstance(mask.get("box"), list) else None,
                    raw_score=float(score) if score is not None else None,
                    calibrated_confidence=float(score) if score is not None else None,
                    artifact_reference=mask.get("mask_reference") or mask.get("artifact_reference"),
                    payload={"target": claim.target_object or claim.object},
                    stance=STANCE_NEUTRAL,
                )
            )
        tool_calls += 1
        done.append(claim.claim_id)

    flags = dict(state.flags)
    if unavailable:
        flags["limitations"] = add_limitations(state, ["segmenter unavailable; segmentation degraded."])
        errors = record_error(state, "segmentation", "segmenter unavailable", capability="segmenter")
    return {
        "evidence": evidence,
        "errors": errors,
        "tool_calls": tool_calls,
        "flags": flags,
        "trace": traced(state, "segmentation", claims=len(done), unavailable=unavailable),
    }


__all__ = ["node"]
