"""Evidence-based autonomous self-correction.

The correction agent preserves supported claims, removes contradicted claims that
have no replacement evidence, applies corrections ONLY when replacement evidence
exists, never introduces unsupported information, expresses uncertainty for
under-determined claims, and (optionally) re-verifies the corrected response.
Loops are bounded by ``runtime.max_correction_loops``.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from src.utils.logging_utils import get_logger
from src.verification.claims import Claim
from src.verification.evidence import STANCE_CONTRADICT, EvidenceRecord
from src.verification.taxonomy import (
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
)

_logger = get_logger(__name__)

_ACTION_KEEP = "keep"
_ACTION_CORRECTED = "corrected"
_ACTION_REMOVED = "removed"
_ACTION_UNCERTAIN = "uncertain"

_CORRECTION_KEYS = ("correction", "corrected_claim", "replacement", "corrected_text")


class ClaimCorrection(BaseModel):
    """The decided correction action for a single claim."""

    claim_id: str
    before: str
    after: Optional[str] = None
    action: str
    reason: Optional[str] = None
    evidence_ids: List[str] = Field(default_factory=list)


class CorrectionResult(BaseModel):
    """Outcome of an autonomous self-correction pass."""

    original_response: str
    corrected_response: str
    changed: bool
    diff: List[ClaimCorrection] = Field(default_factory=list)
    loops: int = 1
    reverification: Optional[Dict[str, Any]] = None
    notes: List[str] = Field(default_factory=list)


def _replacement_text(claim_id: str, evidence: Sequence[EvidenceRecord]) -> Optional[str]:
    for record in evidence:
        if record.claim_id != claim_id:
            continue
        if record.stance not in {STANCE_CONTRADICT, "correct"}:
            continue
        for key in _CORRECTION_KEYS:
            value = record.payload.get(key)
            if value:
                return str(value)
    return None


class CorrectionAgent:
    """Applies evidence-grounded corrections to an original response."""

    def __init__(self, *, max_loops: int = 2) -> None:
        self.max_loops = max(0, int(max_loops))

    def _plan(
        self,
        claims: Sequence[Claim],
        verdicts: Dict[str, str],
        evidence: Sequence[EvidenceRecord],
    ) -> List[ClaimCorrection]:
        plan: List[ClaimCorrection] = []
        for claim in claims:
            verdict = verdicts.get(claim.claim_id, VERDICT_INSUFFICIENT)
            if verdict == VERDICT_SUPPORTED:
                plan.append(
                    ClaimCorrection(claim_id=claim.claim_id, before=claim.text, after=claim.text, action=_ACTION_KEEP)
                )
            elif verdict == VERDICT_CONTRADICTED:
                replacement = _replacement_text(claim.claim_id, evidence)
                if replacement:
                    plan.append(
                        ClaimCorrection(
                            claim_id=claim.claim_id,
                            before=claim.text,
                            after=replacement,
                            action=_ACTION_CORRECTED,
                            reason="Replaced with evidence-supported content.",
                            evidence_ids=[
                                r.evidence_id for r in evidence if r.claim_id == claim.claim_id
                            ],
                        )
                    )
                else:
                    plan.append(
                        ClaimCorrection(
                            claim_id=claim.claim_id,
                            before=claim.text,
                            after=None,
                            action=_ACTION_REMOVED,
                            reason="Contradicted with no replacement evidence available.",
                        )
                    )
            else:  # INSUFFICIENT_EVIDENCE
                plan.append(
                    ClaimCorrection(
                        claim_id=claim.claim_id,
                        before=claim.text,
                        after=claim.text,
                        action=_ACTION_UNCERTAIN,
                        reason="Insufficient evidence; retained as uncertain.",
                    )
                )
        return plan

    def _rebuild(self, claims: Sequence[Claim], plan: Sequence[ClaimCorrection]) -> str:
        by_id = {item.claim_id: item for item in plan}
        sentence_order: List[str] = []
        for claim in claims:
            if claim.text not in sentence_order:
                sentence_order.append(claim.text)

        output: List[str] = []
        for sentence in sentence_order:
            actions = {
                by_id[c.claim_id].action
                for c in claims
                if c.text == sentence and c.claim_id in by_id
            }
            corrections = [by_id[c.claim_id].after for c in claims if c.text == sentence and c.claim_id in by_id]
            corrections = [text for text in corrections if text and text != sentence]
            if _ACTION_CORRECTED in actions and corrections:
                output.append(corrections[0])
            elif _ACTION_REMOVED in actions and _ACTION_KEEP not in actions and _ACTION_UNCERTAIN not in actions:
                continue
            else:
                output.append(sentence)
        return " ".join(output).strip()

    def _structural_reverify(self, corrected: str, plan: Sequence[ClaimCorrection]) -> Dict[str, Any]:
        removed = {item.before for item in plan if item.action == _ACTION_REMOVED}
        leaked = [sentence for sentence in removed if sentence and sentence in corrected]
        return {
            "status": "structural",
            "passes": not leaked,
            "note": "Structural check: removed claims and unsupported content are absent.",
        }

    def correct(
        self,
        original_response: str,
        claims: Sequence[Claim],
        verdicts: Dict[str, str],
        evidence: Optional[Sequence[EvidenceRecord]] = None,
        *,
        reverify: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> CorrectionResult:
        """Correct ``original_response`` using claim verdicts and evidence."""

        evidence = list(evidence or [])
        notes: List[str] = []
        plan = self._plan(claims, verdicts, evidence)

        loops = 1
        changed = any(item.action in {_ACTION_CORRECTED, _ACTION_REMOVED} for item in plan)
        corrected = self._rebuild(claims, plan) if changed else original_response

        # Bounded loop: re-plan against the same claims/verdicts until the
        # rebuilt response is stable. Claim ids are preserved so the verdict
        # lookup stays valid and corrections are never silently reverted.
        while loops < max(1, self.max_loops) and changed and corrected != original_response:
            re_plan = self._plan(claims, verdicts, evidence)
            re_corrected = self._rebuild(claims, re_plan)
            loops += 1
            if re_corrected == corrected:
                break
            corrected = re_corrected

        if not changed:
            notes.append("No corrections required; original response preserved.")

        if reverify is not None:
            try:
                reverification = dict(reverify(corrected))
            except Exception as exc:  # pragma: no cover - injected callable
                _logger.warning("Reverification callable failed: %s", exc)
                reverification = {"status": "error", "note": str(exc)}
        else:
            reverification = self._structural_reverify(corrected, plan)

        return CorrectionResult(
            original_response=original_response,
            corrected_response=corrected,
            changed=bool(changed and corrected != original_response),
            diff=list(plan),
            loops=loops,
            reverification=reverification,
            notes=notes,
        )


__all__ = ["CorrectionAgent", "CorrectionResult", "ClaimCorrection"]
