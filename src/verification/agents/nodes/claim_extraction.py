"""Node 4 — Atomic claim extraction.

Tries VLM-assisted structured extraction first (when a media-understanding model
that exposes ``extract_claims`` is configured) and falls back to the deterministic
rule-based extractor whenever the VLM is unavailable or returns nothing usable.
The rule extractor is offline and always available, so claim extraction never
fabricates claims and never blocks the pipeline.
"""

from __future__ import annotations

from typing import Any, Dict, List

from src.utils.errors import ModelNotReadyError
from src.utils.logging_utils import get_logger
from src.verification.agents.nodes import add_limitations
from src.verification.agents.state import VerificationContext, VerificationState, traced

_logger = get_logger(__name__)


def _vlm_claims(state: VerificationState, ctx: VerificationContext, text: str) -> List[Any]:
    """Attempt VLM-assisted atomic claim extraction; return ``[]`` on any failure."""

    service = ctx.deps.media_understanding
    extract_claims = getattr(service, "extract_claims", None)
    if not callable(extract_claims):
        return []
    try:
        payload = extract_claims(text, question=state.question)
    except ModelNotReadyError:
        return []
    except Exception as exc:  # pragma: no cover - defensive; VLM providers are flaky
        _logger.warning("VLM-assisted claim extraction failed, using rules: %s", exc)
        return []
    return ctx.claim_extractor.extract_from_vlm(payload)


def node(state: VerificationState, ctx: VerificationContext) -> Dict[str, Any]:
    """Extract atomic claims from the original response (or candidate answer)."""

    text = state.original_response or state.candidate_answer or ""
    claims: List[Any] = []
    source = "rule"
    if text:
        claims = _vlm_claims(state, ctx, text)
        if claims:
            source = "vlm"
        else:
            claims = ctx.claim_extractor.extract_from_text(text)

    flags = dict(state.flags)
    if not claims:
        flags["limitations"] = add_limitations(state, ["No atomic claims could be extracted."])
    return {
        "claims": claims,
        "flags": flags,
        "trace": traced(state, "claim_extraction", num_claims=len(claims), source=source),
    }


__all__ = ["node"]
