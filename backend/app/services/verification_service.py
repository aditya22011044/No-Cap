"""Verification orchestration service.

Bridges HTTP requests to :class:`src.verification.verifier.Verifier`. The service
resolves media through :class:`~backend.app.services.media_service.MediaService`,
runs the agentic verification pipeline and returns the canonical
:class:`~backend.app.schemas.analysis.AnalysisResponse`.

The service **never trains and never downloads**; when a required artifact or
foundation model is absent the verifier raises
:class:`~src.utils.errors.ModelNotReadyError` (HTTP 409), which the API layer maps
onto the structured error envelope.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from backend.app.schemas.analysis import AnalysisResponse
from src.utils.errors import ValidationError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class VerificationService:
    """Compose media resolution + the verification graph behind a typed API."""

    def __init__(self, *, models: Any, media: Any, settings: Any) -> None:
        self.models = models
        self.media = media
        self.settings = settings

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _verifier(self) -> Any:
        return self.models.verifier()

    def _resolve(
        self,
        *,
        file_id: Optional[str],
        media_url: Optional[str],
        expected: Optional[str] = None,
    ) -> Dict[str, Any]:
        resolved = self.media.resolve(
            file_id=file_id,
            media_url=media_url,
            default_media_type=expected or "image",
        )
        if expected is not None and resolved["media_type"] != expected:
            raise ValidationError(
                f"Expected {expected} media but received {resolved['media_type']}.",
                hint=f"Upload the media through /upload/{expected}.",
                context={"expected": expected, "actual": resolved["media_type"]},
            )
        return resolved

    def _finalise(
        self,
        report: Any,
        *,
        resolved: Dict[str, Any],
        file_id: Optional[str],
    ) -> AnalysisResponse:
        response = AnalysisResponse.from_report(report)
        response.media_url = resolved.get("url")
        response.media_reference = resolved.get("reference")
        response.created_at = _now_iso()
        if file_id:
            # Record the upload id so history/feedback can reference the media.
            response.model_versions = dict(response.model_versions or {})
        return response

    def _media_id(self, file_id: Optional[str], resolved: Dict[str, Any]) -> Optional[str]:
        return file_id or None

    # ------------------------------------------------------------------ #
    # Image / video analysis
    # ------------------------------------------------------------------ #
    def analyze_image(
        self,
        *,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
        candidate_answer: Optional[str] = None,
        original_response: Optional[str] = None,
    ) -> AnalysisResponse:
        """Verify an AI response about a single image."""

        resolved = self._resolve(file_id=file_id, media_url=media_url, expected="image")
        report = self._verifier().verify_image(
            resolved["reference"],
            question=question,
            candidate_answer=candidate_answer,
            original_response=original_response,
            media_id=self._media_id(file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=file_id)

    def analyze_video(
        self,
        *,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
        candidate_answer: Optional[str] = None,
        original_response: Optional[str] = None,
    ) -> AnalysisResponse:
        """Verify an AI response about a video against temporal evidence."""

        resolved = self._resolve(file_id=file_id, media_url=media_url, expected="video")
        report = self._verifier().verify_video(
            resolved["reference"],
            question=question,
            candidate_answer=candidate_answer,
            original_response=original_response,
            media_id=self._media_id(file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=file_id)

    # ------------------------------------------------------------------ #
    # Single-claim / grounding / segmentation / counterfactual
    # ------------------------------------------------------------------ #
    def verify_claim(
        self,
        *,
        claim: str,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
    ) -> AnalysisResponse:
        """Verify a single claim against a media item."""

        resolved = self._resolve(file_id=file_id, media_url=media_url)
        report = self._verifier().verify_claim(
            claim,
            resolved["reference"],
            question=question,
            media_type=resolved["media_type"],
            media_id=self._media_id(file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=file_id)

    def analyze_grounding(
        self,
        *,
        query: str,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
    ) -> AnalysisResponse:
        """Analyse region-level grounding reliability for a query/claim."""

        resolved = self._resolve(file_id=file_id, media_url=media_url, expected="image")
        report = self._verifier().analyze_grounding(
            query,
            resolved["reference"],
            question=question,
            media_id=self._media_id(file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=file_id)

    def analyze_segmentation(
        self,
        *,
        query: Optional[str] = None,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
    ) -> AnalysisResponse:
        """Analyse segmentation evidence for a query/claim."""

        resolved = self._resolve(file_id=file_id, media_url=media_url, expected="image")
        report = self._verifier().analyze_segmentation(
            query or "",
            resolved["reference"],
            media_id=self._media_id(file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=file_id)

    def analyze_counterfactual(
        self,
        *,
        query: str,
        original_file_id: Optional[str] = None,
        original_url: Optional[str] = None,
        counterfactual_file_id: Optional[str] = None,
        counterfactual_url: Optional[str] = None,
    ) -> AnalysisResponse:
        """Run counterfactual consistency analysis for a response.

        The counterfactual reference is accepted for provenance; the verification
        graph's counterfactual capability consumes the *original* media reference
        (its interface takes a single reference), so no unsupported second-image
        behaviour is fabricated.
        """

        resolved = self._resolve(
            file_id=original_file_id or counterfactual_file_id,
            media_url=original_url or counterfactual_url,
        )
        report = self._verifier().analyze_counterfactual(
            query,
            resolved["reference"],
            media_type=resolved["media_type"],
            media_id=self._media_id(original_file_id or counterfactual_file_id, resolved),
        )
        return self._finalise(report, resolved=resolved, file_id=original_file_id or counterfactual_file_id)

    # ------------------------------------------------------------------ #
    # Generation modes (reactive / proactive)
    # ------------------------------------------------------------------ #
    def generate_reactive(
        self,
        *,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
        original_response: Optional[str] = None,
        candidate_answer: Optional[str] = None,
    ) -> AnalysisResponse:
        """Reactive mode: verify an existing AI response against the media."""

        if not getattr(self.settings, "enable_reactive_mode", True):
            raise ValidationError(
                "Reactive mode is disabled in this deployment.",
                hint="Enable runtime.enable_reactive_mode in configs/inference.yaml.",
            )
        return self._generate(
            file_id=file_id,
            media_url=media_url,
            question=question,
            original_response=original_response,
            candidate_answer=candidate_answer,
        )

    def generate_proactive(
        self,
        *,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        question: Optional[str] = None,
        original_response: Optional[str] = None,
        candidate_answer: Optional[str] = None,
    ) -> AnalysisResponse:
        """Proactive mode: verify *and* surface the evidence-grounded correction."""

        if not getattr(self.settings, "enable_proactive_mode", True):
            raise ValidationError(
                "Proactive mode is disabled in this deployment.",
                hint="Enable runtime.enable_proactive_mode in configs/inference.yaml.",
            )
        return self._generate(
            file_id=file_id,
            media_url=media_url,
            question=question,
            original_response=original_response,
            candidate_answer=candidate_answer,
        )

    def _generate(
        self,
        *,
        file_id: Optional[str],
        media_url: Optional[str],
        question: Optional[str],
        original_response: Optional[str],
        candidate_answer: Optional[str],
    ) -> AnalysisResponse:
        resolved = self._resolve(file_id=file_id, media_url=media_url)
        verifier = self._verifier()
        if resolved["media_type"] == "video":
            report = verifier.verify_video(
                resolved["reference"],
                question=question,
                candidate_answer=candidate_answer,
                original_response=original_response,
                media_id=self._media_id(file_id, resolved),
            )
        else:
            report = verifier.verify_image(
                resolved["reference"],
                question=question,
                candidate_answer=candidate_answer,
                original_response=original_response,
                media_id=self._media_id(file_id, resolved),
            )
        return self._finalise(report, resolved=resolved, file_id=file_id)


__all__ = ["VerificationService"]
