"""Agentic verification state and dependency injection.

The verification graph is deliberately *dependency injected*: every model or
service the graph may call is an optional attribute on :class:`VerificationDeps`.
When a capability is absent the graph records a limitation and produces an
``INSUFFICIENT_EVIDENCE`` outcome rather than a fabricated verdict.

``Null*`` implementations exist so the graph can be constructed in tests and in
the backend without any models present; calling one raises
:class:`~src.utils.errors.ModelNotReadyError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from src.utils.errors import ModelNotReadyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

#: Capability names, shared by the graph, the verifier and the backend.
CAPABILITY_NAMES: tuple[str, ...] = (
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
)


# --------------------------------------------------------------------------- #
# Capability protocols
# --------------------------------------------------------------------------- #
def _not_ready(capability: str) -> ModelNotReadyError:
    return ModelNotReadyError(
        f"Capability '{capability}' is not configured.",
        hint=(
            "Provision the corresponding foundation/trained model and inject it via "
            "VerificationDeps. The backend never auto-trains or auto-downloads."
        ),
        context={"capability": capability},
    )


@runtime_checkable
class MediaUnderstandingService(Protocol):
    def describe(
        self, media_reference: str, *, question: Optional[str] = None, media_type: str = "image"
    ) -> Dict[str, Any]: ...


@runtime_checkable
class ObjectDetector(Protocol):
    def detect(self, media_reference: str, queries: Sequence[str], **kwargs: Any) -> List[Dict[str, Any]]: ...


@runtime_checkable
class Segmenter(Protocol):
    def segment(self, media_reference: str, prompts: Sequence[str], **kwargs: Any) -> List[Dict[str, Any]]: ...


@runtime_checkable
class SceneGraphProvider(Protocol):
    def triplets(self, media_reference: str, **kwargs: Any) -> List[Dict[str, Any]]: ...


@runtime_checkable
class ClaimVerifierModel(Protocol):
    def predict(self, features: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]: ...


@runtime_checkable
class GroundingVerifierModel(Protocol):
    def predict(self, features: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]: ...


@runtime_checkable
class VideoActionModel(Protocol):
    def predict(self, media_reference: str, claim_text: str, **kwargs: Any) -> Dict[str, Any]: ...


@runtime_checkable
class HallucinationClassifierModel(Protocol):
    def predict(self, features: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]: ...


@runtime_checkable
class UncertaintyEstimatorModel(Protocol):
    def predict(self, features: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]: ...


@runtime_checkable
class CounterfactualModel(Protocol):
    def analyze(
        self,
        response: str,
        *,
        question: Optional[str] = None,
        media_reference: str = "",
        **kwargs: Any,
    ) -> Dict[str, Any]: ...


@runtime_checkable
class TextEncoder(Protocol):
    def encode(self, texts: Sequence[str], **kwargs: Any) -> Any: ...


@runtime_checkable
class MultimodalEncoder(Protocol):
    def similarity(self, media_reference: str, texts: Sequence[str], **kwargs: Any) -> List[float]: ...


# --------------------------------------------------------------------------- #
# Null implementations (raise on use)
# --------------------------------------------------------------------------- #
class _NullCapability:
    """Base for null capabilities; raises when a method is invoked."""

    capability: str = "capability"

    def _raise(self) -> ModelNotReadyError:
        raise _not_ready(self.capability)


class NullMediaUnderstanding(_NullCapability):
    capability = "media_understanding"

    def describe(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullObjectDetector(_NullCapability):
    capability = "object_detector"

    def detect(self, *_: Any, **__: Any) -> List[Dict[str, Any]]:
        self._raise()
        return []


class NullSegmenter(_NullCapability):
    capability = "segmenter"

    def segment(self, *_: Any, **__: Any) -> List[Dict[str, Any]]:
        self._raise()
        return []


class NullSceneGraph(_NullCapability):
    capability = "scene_graph"

    def triplets(self, *_: Any, **__: Any) -> List[Dict[str, Any]]:
        self._raise()
        return []


class NullClaimVerifier(_NullCapability):
    capability = "claim_verifier"

    def predict(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullGroundingVerifier(_NullCapability):
    capability = "grounding_verifier"

    def predict(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullVideoAction(_NullCapability):
    capability = "video_action"

    def predict(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullHallucinationClassifier(_NullCapability):
    capability = "hallucination_classifier"

    def predict(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullUncertaintyEstimator(_NullCapability):
    capability = "uncertainty_estimator"

    def predict(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullCounterfactualModel(_NullCapability):
    capability = "counterfactual_model"

    def analyze(self, *_: Any, **__: Any) -> Dict[str, Any]:
        self._raise()
        return {}


class NullTextEncoder(_NullCapability):
    capability = "text_encoder"

    def encode(self, *_: Any, **__: Any) -> Any:
        self._raise()
        return None


class NullMultimodalEncoder(_NullCapability):
    capability = "multimodal_encoder"

    def similarity(self, *_: Any, **__: Any) -> List[float]:
        self._raise()
        return []


# --------------------------------------------------------------------------- #
# Dependency container
# --------------------------------------------------------------------------- #
@dataclass
class VerificationDeps:
    """Optional, injectable capabilities used by the verification graph."""

    media_understanding: Optional[Any] = None
    object_detector: Optional[Any] = None
    segmenter: Optional[Any] = None
    scene_graph: Optional[Any] = None
    claim_verifier: Optional[Any] = None
    grounding_verifier: Optional[Any] = None
    video_action: Optional[Any] = None
    hallucination_classifier: Optional[Any] = None
    uncertainty_estimator: Optional[Any] = None
    counterfactual_model: Optional[Any] = None
    text_encoder: Optional[Any] = None
    multimodal_encoder: Optional[Any] = None
    retriever: Optional[Any] = None
    #: Optional structured logger/metrics sink (unused by default).
    metrics: Optional[Any] = None

    def get(self, name: str) -> Optional[Any]:
        """Return the capability named ``name`` (or ``None``)."""

        return getattr(self, name, None)

    def has(self, name: str) -> bool:
        return self.get(name) is not None

    def available(self) -> List[str]:
        return [name for name in CAPABILITY_NAMES if self.has(name)]

    def missing(self, *names: str) -> List[str]:
        return [name for name in names if not self.has(name)]


# --------------------------------------------------------------------------- #
# Graph state
# --------------------------------------------------------------------------- #
class VerificationState(BaseModel):
    """Mutable state threaded through every verification graph node."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    analysis_id: str
    media_reference: str
    media_type: str = "image"
    media_id: Optional[str] = None
    question: Optional[str] = None
    candidate_answer: Optional[str] = None
    original_response: Optional[str] = None

    # Populated by the graph.
    claims: List[Any] = Field(default_factory=list)
    evidence: List[Any] = Field(default_factory=list)
    routing: Dict[str, List[str]] = Field(default_factory=dict)
    verdicts: Dict[str, str] = Field(default_factory=dict)
    hallucination_categories: List[str] = Field(default_factory=list)
    uncertainty: Optional[Dict[str, Any]] = None
    corrected_response: Optional[str] = None
    reverification: Optional[Dict[str, Any]] = None
    premise: Optional[Dict[str, Any]] = None
    media_understanding: Optional[Dict[str, Any]] = None

    trace: List[Dict[str, Any]] = Field(default_factory=list)
    errors: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    flags: Dict[str, Any] = Field(default_factory=dict)

    # Budgets / bookkeeping.
    max_tool_calls: int = 24
    tool_calls: int = 0
    correction_loops: int = 0

    # ------------------------------------------------------------------ #
    def add_trace(self, node: str, *, status: str = "ok", detail: Optional[str] = None, **extra: Any) -> None:
        step = {"step": len(self.trace) + 1, "node": node, "status": status}
        if detail:
            step["detail"] = detail
        step.update(extra)
        self.trace.append(step)

    def add_error(self, node: str, message: str, *, kind: str = "error", **extra: Any) -> None:
        record = {"node": node, "kind": kind, "message": message}
        record.update(extra)
        self.errors.append(record)

    def add_limitation(self, message: str) -> None:
        if message and message not in self.limitations:
            self.limitations.append(message)

    def note_capability_gap(self, capability: str, *, purpose: str) -> None:
        self.add_limitation(f"{purpose}: '{capability}' capability is not configured.")

    def budget_available(self) -> bool:
        return self.tool_calls < max(0, self.max_tool_calls)

    def spend_tool_call(self, count: int = 1) -> None:
        self.tool_calls += count

    def finalize_flags(self) -> None:
        """Mirror limitations into ``flags`` (the verifier reads them there)."""

        self.flags["limitations"] = list(self.limitations)
        self.flags.setdefault("tool_calls", self.tool_calls)

    def to_dict(self) -> Dict[str, Any]:
        """Serialise state to a plain dictionary (used by LangGraph)."""

        return self.model_dump()

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "VerificationState":
        """Reconstruct state from a dictionary (used by LangGraph)."""

        return cls.model_validate(data)


# --------------------------------------------------------------------------- #
# Pure helpers used by graph nodes (they return full field replacements)
# --------------------------------------------------------------------------- #
def record_error(
    state: VerificationState,
    node: str,
    message: str,
    *,
    kind: str = "error",
    **extra: Any,
) -> List[Dict[str, Any]]:
    """Return a *new* errors list with a record for ``node`` appended."""

    record: Dict[str, Any] = {"node": node, "kind": kind, "message": message}
    record.update(extra)
    return list(state.errors) + [record]


def traced(state: VerificationState, node: str, *, status: str = "ok", **extra: Any) -> List[Dict[str, Any]]:
    """Return a *new* trace list with a step for ``node`` appended."""

    step: Dict[str, Any] = {"step": len(state.trace) + 1, "node": node, "status": status}
    step.update(extra)
    return list(state.trace) + [step]


@dataclass
class VerificationContext:
    """Immutable collaborators shared across nodes for one verification run."""

    config: Any
    claim_extractor: Any
    deps: VerificationDeps = field(default_factory=VerificationDeps)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self.config.get(key, default)
        except AttributeError:  # pragma: no cover - defensive
            return default

    def config_get(self, key: str, default: Any = None) -> Any:
        return self.get(key, default)


__all__ = [
    "CAPABILITY_NAMES",
    "record_error",
    "traced",
    "VerificationDeps",
    "VerificationState",
    "VerificationContext",
    "MediaUnderstandingService",
    "ObjectDetector",
    "Segmenter",
    "SceneGraphProvider",
    "ClaimVerifierModel",
    "GroundingVerifierModel",
    "VideoActionModel",
    "HallucinationClassifierModel",
    "UncertaintyEstimatorModel",
    "CounterfactualModel",
    "TextEncoder",
    "MultimodalEncoder",
    "NullMediaUnderstanding",
    "NullObjectDetector",
    "NullSegmenter",
    "NullSceneGraph",
    "NullClaimVerifier",
    "NullGroundingVerifier",
    "NullVideoAction",
    "NullHallucinationClassifier",
    "NullUncertaintyEstimator",
    "NullCounterfactualModel",
    "NullTextEncoder",
    "NullMultimodalEncoder",
]
