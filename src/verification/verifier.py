"""Top-level verification orchestration API used by the backend.

:class:`Verifier` composes the agentic graph and exposes stable entry points for
image/video verification, single-claim checks, grounding, segmentation and
counterfactual analysis. Missing trained artifacts / foundation models raise
:class:`ModelNotReadyError` with actionable guidance; the verifier never trains.
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Optional, Sequence

from src.utils.config import Config, load_config
from src.utils.errors import ModelNotReadyError
from src.utils.io import stable_hash
from src.utils.logging_utils import get_logger
from src.verification.agents.graph import CompiledGraph, build_graph, run_pipeline
from src.verification.agents.state import VerificationDeps, VerificationState
from src.verification.claims import ClaimExtractor
from src.verification.report import AnalysisReport, build_report

_logger = get_logger(__name__)


class Verifier:
    """Composes the verification pipeline and exposes the backend-facing API."""

    def __init__(
        self,
        deps: Optional[VerificationDeps] = None,
        *,
        config: Optional[Config] = None,
        claim_extractor: Optional[ClaimExtractor] = None,
        retriever: Optional[Any] = None,
        root: Optional[str] = None,
        graph: Optional[CompiledGraph] = None,
    ) -> None:
        self.deps = deps or VerificationDeps()
        if retriever is not None:
            self.deps.retriever = retriever
        self.config = config if config is not None else load_config("inference", root=root)
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.graph = graph or build_graph(self.deps, config=self.config, claim_extractor=self.claim_extractor)

    # ------------------------------------------------------------------ #
    # Readiness guards
    # ------------------------------------------------------------------ #
    def _require_any(self, *names: str, label: str, hint: Optional[str] = None) -> None:
        if all(self.deps.get(name) is None for name in names):
            raise ModelNotReadyError(
                f"{label} requires a configured model; none of {list(names)} is available.",
                hint=hint
                or (
                    "Provision the foundation/trained model and pass it via "
                    "Verifier(deps=VerificationDeps(...)). The backend never auto-trains."
                ),
                context={"required_any_of": list(names)},
            )

    # ------------------------------------------------------------------ #
    # Core runner
    # ------------------------------------------------------------------ #
    def _run(
        self,
        *,
        media_type: str,
        media_reference: str,
        question: Optional[str] = None,
        candidate_answer: Optional[str] = None,
        original_response: Optional[str] = None,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        response = original_response or candidate_answer
        resolved_id = analysis_id or "analysis_" + stable_hash(
            {
                "media_reference": media_reference,
                "question": question,
                "response": response,
                "nonce": uuid.uuid4().hex,
            }
        )[:12]

        state = VerificationState(
            analysis_id=resolved_id,
            media_reference=media_reference,
            media_type=media_type,
            question=question,
            candidate_answer=candidate_answer,
            # ``response`` prefers an explicit original_response but falls back to
            # the candidate answer, so verification/correction/report operate on the
            # actual text under review even when callers only supply candidate_answer.
            original_response=response,
            max_tool_calls=int(self.config.get("runtime.max_tool_calls", 24) or 24),
        )
        if media_id is not None:
            state.flags["media_id"] = media_id

        started = time.perf_counter()
        final = run_pipeline(
            state,
            self.deps,
            config=self.config,
            claim_extractor=self.claim_extractor,
            context=self.graph.context,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
        final.flags["processing_time_ms"] = elapsed_ms

        report_payload = final.flags.get("report")
        if report_payload:
            report = AnalysisReport(**report_payload)
            report.processing_time_ms = elapsed_ms
            return report

        return build_report(
            analysis_id=final.analysis_id,
            status="completed" if not final.errors else "completed_with_warnings",
            media_type=final.media_type,
            question=final.question,
            original_response=final.original_response,
            overall_verdict=None,
            evidence=[record.to_dict() for record in final.evidence],
            hallucination_categories=final.hallucination_categories,
            uncertainty=final.uncertainty,
            corrected_response=final.corrected_response,
            reverification=final.reverification,
            agent_trace=list(final.trace),
            processing_time_ms=elapsed_ms,
            limitations=list(final.flags.get("limitations", [])),
        )

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def verify_image(
        self,
        media_reference: str,
        *,
        question: Optional[str] = None,
        candidate_answer: Optional[str] = None,
        original_response: Optional[str] = None,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Verify an AI response about a single image against visual evidence."""

        self._require_any(
            "media_understanding",
            "object_detector",
            label="Image verification",
            hint="Provide a VLM (media_understanding) and/or an object detector.",
        )
        return self._run(
            media_type="image",
            media_reference=media_reference,
            question=question,
            candidate_answer=candidate_answer,
            original_response=original_response,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def verify_video(
        self,
        media_reference: str,
        *,
        question: Optional[str] = None,
        candidate_answer: Optional[str] = None,
        original_response: Optional[str] = None,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Verify an AI response about a video against temporal visual evidence."""

        self._require_any(
            "video_action",
            "media_understanding",
            label="Video verification",
            hint="Provide a trained video-action model (and optionally a VLM).",
        )
        return self._run(
            media_type="video",
            media_reference=media_reference,
            question=question,
            candidate_answer=candidate_answer,
            original_response=original_response,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def verify_claim(
        self,
        claim_text: str,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_type: str = "image",
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Verify a single claim against a media item."""

        self._require_any(
            "media_understanding",
            "object_detector",
            label="Claim verification",
            hint="Provide a detector and/or a VLM to verify individual claims.",
        )
        return self._run(
            media_type=media_type,
            media_reference=media_reference,
            question=question,
            candidate_answer=claim_text,
            original_response=claim_text,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def analyze_grounding(
        self,
        claim_text: str,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Analyse region-level grounding reliability for a claim."""

        self._require_any(
            "grounding_verifier",
            label="Grounding analysis",
            hint="Provide a trained grounding-reliability model (grounding_verifier).",
        )
        return self._run(
            media_type="image",
            media_reference=media_reference,
            question=question,
            candidate_answer=claim_text,
            original_response=claim_text,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def analyze_segmentation(
        self,
        claim_text: str,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Analyse segmentation evidence for a claim."""

        self._require_any(
            "segmenter",
            label="Segmentation analysis",
            hint="Provide a promptable segmenter (segmenter) such as SAM 2.",
        )
        return self._run(
            media_type="image",
            media_reference=media_reference,
            question=question,
            candidate_answer=claim_text,
            original_response=claim_text,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def analyze_counterfactual(
        self,
        original_response: str,
        media_reference: str,
        *,
        question: Optional[str] = None,
        media_type: str = "image",
        media_id: Optional[str] = None,
        analysis_id: Optional[str] = None,
    ) -> AnalysisReport:
        """Run counterfactual verification on a response."""

        self._require_any(
            "counterfactual_model",
            label="Counterfactual analysis",
            hint="Provide a trained counterfactual model (counterfactual_model).",
        )
        return self._run(
            media_type=media_type,
            media_reference=media_reference,
            question=question,
            original_response=original_response,
            media_id=media_id,
            analysis_id=analysis_id,
        )

    def available_capabilities(self) -> Sequence[str]:
        """List the dependency capabilities that are currently configured."""

        names = [
            "media_understanding",
            "object_detector",
            "segmenter",
            "scene_graph",
            "claim_verifier",
            "grounding_verifier",
            "video_action",
            "hallucination_classifier",
            "uncertainty_estimator",
            "counterfactual_model",
            "text_encoder",
            "multimodal_encoder",
            "retriever",
        ]
        return [name for name in names if self.deps.get(name) is not None]


__all__ = ["Verifier"]
