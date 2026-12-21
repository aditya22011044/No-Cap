"""Autonomous self-correction service (wrapper over :class:`CorrectionAgent`)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Sequence

from src.verification.correction import CorrectionAgent, CorrectionResult


class CorrectionService:
    """Apply evidence-grounded corrections to an original response."""

    def __init__(self, *, max_loops: int = 2) -> None:
        self._agent = CorrectionAgent(max_loops=max_loops)

    @property
    def max_loops(self) -> int:
        return self._agent.max_loops

    def correct(
        self,
        original_response: str,
        claims: Sequence[Any],
        verdicts: Dict[str, str],
        evidence: Sequence[Any],
        *,
        reverify: Optional[Callable[[str], Dict[str, Any]]] = None,
    ) -> CorrectionResult:
        """Run one bounded self-correction pass."""

        return self._agent.correct(
            original_response,
            list(claims),
            dict(verdicts),
            list(evidence),
            reverify=reverify,
        )


__all__ = ["CorrectionService"]
