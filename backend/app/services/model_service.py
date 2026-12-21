"""Model registry access, readiness reporting and verification wiring.

The backend never trains. This service:

* exposes the read-only model registry / readiness snapshot;
* assembles :class:`VerificationDeps` from the *available* trained models and
  foundation providers;
* builds the :class:`~src.verification.verifier.Verifier` lazily.

When nothing is provisioned the verifier still constructs, but each analysis
entry point raises :class:`ModelNotReadyError` (HTTP 409) with actionable
guidance — the backend never fabricates a prediction.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.app.models import registry as model_registry
from backend.app.models.foundation_manager import FoundationManager, build_manager
from backend.app.models.loader import artifacts_present, load_model, loaded_model_ids
from backend.app.models.remote_vlm import build_remote_vlm, remote_vlm_info
from src.ml.registry_manifest import VARIANT_BASE_MODEL
from src.utils.errors import NoCapError
from src.utils.logging_utils import get_logger
from src.verification.agents.state import CAPABILITY_NAMES, VerificationDeps
from src.verification.verifier import Verifier

_logger = get_logger(__name__)

#: ``model_id`` -> :class:`VerificationDeps` attribute it satisfies (primary/idle load set).
_CUSTOM_MODEL_CAPABILITIES: Dict[str, str] = {
    "claim_verifier": "claim_verifier",
    "hallucination_classifier": "hallucination_classifier",
    "uncertainty_classifier": "uncertainty_estimator",
    "grounding_verifier": "grounding_verifier",
    "video_verifier": "video_action",
}

#: Dataset-specific variants report against the same capability as their base model.
_VARIANT_CAPABILITIES: Dict[str, str] = {
    variant: _CUSTOM_MODEL_CAPABILITIES[base] for variant, base in VARIANT_BASE_MODEL.items()
}

#: Human-readable purpose for each universal-engine capability (capability matrix).
_CAPABILITY_PURPOSES: Dict[str, str] = {
    "media_understanding": "Caption / describe media via a vision-language model.",
    "object_detector": "Open-vocabulary object detection with bounding boxes.",
    "segmenter": "Segmentation masks for referenced regions.",
    "scene_graph": "Scene-relationship triplets.",
    "claim_verifier": "Trained claim verdict head (SUPPORTED / CONTRADICTED / INSUFFICIENT).",
    "grounding_verifier": "Trained grounding-reliability head.",
    "video_action": "Trained temporal video-claim head.",
    "hallucination_classifier": "Trained hallucination-type classifier.",
    "uncertainty_estimator": "Trained answerability / uncertainty head.",
    "counterfactual_model": "Counterfactual comparison model.",
    "text_encoder": "Sentence / text embedding encoder.",
    "multimodal_encoder": "Image-text similarity encoder (CLIP).",
    "retriever": "Evidence retrieval / RAG.",
}


class ModelService:
    """Registry + readiness + lazily-built verifier."""

    def __init__(
        self,
        settings: Any,
        *,
        foundation: Optional[FoundationManager] = None,
        retriever: Optional[Any] = None,
    ) -> None:
        self.settings = settings
        self.root: Optional[str] = getattr(settings, "project_root", None) or None
        self._foundation = foundation
        self._retriever = retriever
        self._verifier: Optional[Verifier] = None

    # ------------------------------------------------------------------ #
    # Registry
    # ------------------------------------------------------------------ #
    @property
    def foundation(self) -> FoundationManager:
        if self._foundation is None:
            self._foundation = build_manager(root=self.root)
        return self._foundation

    def manifests(self) -> List[Dict[str, Any]]:
        return model_registry.list_manifests(self.root)

    def manifest(self, model_id: str) -> Optional[Dict[str, Any]]:
        return model_registry.get_manifest(model_id, self.root)

    def readiness(self) -> List[Dict[str, Any]]:
        return model_registry.readiness(self.root)

    def registry_snapshot(self) -> Dict[str, Dict[str, Any]]:
        return model_registry.registry_snapshot(self.root)

    def foundation_status(self) -> List[Dict[str, Any]]:
        records = list(self.foundation.availability())
        records.append(remote_vlm_info(self.settings))
        return records

    def capabilities(self) -> Dict[str, Any]:
        """Return the capability matrix for the universal verification engine.

        For every capability the graph may call, report whether it is currently
        satisfiable and which model/provider backs it. Derived from the custom
        model readiness snapshot and the foundation/remote provider status — it
        never loads weights, so it is cheap and side-effect free.
        """

        providers: Dict[str, List[str]] = {}
        missing: Dict[str, List[str]] = {}

        ready_rows = {row.get("model_id"): row for row in self.readiness()}
        reporting_capabilities = {**_CUSTOM_MODEL_CAPABILITIES, **_VARIANT_CAPABILITIES}
        for model_id, capability in reporting_capabilities.items():
            row = ready_rows.get(model_id)
            if row is None:
                continue
            if row.get("ready"):
                providers.setdefault(capability, []).append(model_id)
            else:
                missing.setdefault(capability, []).extend(row.get("missing_dependencies") or [])

        for record in self.foundation_status():
            declared = record.get("capabilities") or [record.get("capability")]
            capabilities_names = [name for name in declared if name]
            if not capabilities_names:
                continue
            name = record.get("name") or record.get("model_id") or capabilities_names[0]
            for capability in capabilities_names:
                if record.get("available"):
                    providers.setdefault(capability, []).append(name)
                else:
                    missing.setdefault(capability, []).extend(record.get("missing_dependencies") or [])

        if self._retriever is not None:
            providers.setdefault("retriever", []).append("evidence_index")

        capabilities: List[Dict[str, Any]] = []
        for name in CAPABILITY_NAMES:
            provided = providers.get(name, [])
            capabilities.append(
                {
                    "capability": name,
                    "purpose": _CAPABILITY_PURPOSES.get(name),
                    "available": bool(provided),
                    "provided_by": provided,
                    "missing_dependencies": sorted({dep for dep in missing.get(name, []) if dep}),
                }
            )
        return {"capabilities": capabilities, "models": self.manifests()}

    # ------------------------------------------------------------------ #
    # Dependencies / verifier
    # ------------------------------------------------------------------ #
    def custom_deps(self) -> VerificationDeps:
        """Load every *ready* custom model and map it onto a capability."""

        deps = VerificationDeps()
        for model_id, capability in _CUSTOM_MODEL_CAPABILITIES.items():
            if not artifacts_present(model_id, root=self.root):
                continue
            try:
                model = load_model(model_id, root=self.root)
            except NoCapError as exc:
                _logger.warning("Skipping custom model '%s': %s", model_id, exc.message)
                continue
            setattr(deps, capability, model)
        return deps

    def deps(self) -> VerificationDeps:
        """Combine custom-model, foundation and remote capabilities.

        A hosted remote VLM (when the operator opts in and supplies an API key)
        supplies ``media_understanding`` and ``object_detector`` so the graph can
        run without local foundation weights.
        """

        extra = self.custom_deps()
        remote = build_remote_vlm(self.settings)
        if remote is not None:
            for capability in ("media_understanding", "object_detector"):
                if getattr(extra, capability, None) is None:
                    setattr(extra, capability, remote)
        deps = self.foundation.deps(extra=extra)
        if self._retriever is not None and getattr(deps, "retriever", None) is None:
            deps.retriever = self._retriever
        return deps

    def verifier(self) -> Verifier:
        """Return the process-wide verifier (built lazily)."""

        if self._verifier is None:
            self._verifier = Verifier(deps=self.deps(), root=self.root, retriever=self._retriever)
        return self._verifier

    def reset(self) -> None:
        """Drop cached verifier/foundation objects (used by tests)."""

        self._verifier = None
        self._foundation = None

    # ------------------------------------------------------------------ #
    # GPU / status
    # ------------------------------------------------------------------ #
    def gpu_health(self) -> Dict[str, Any]:
        """Return a CUDA/GPU health record (degrades gracefully without torch)."""

        if not model_registry.torch_available():
            return {
                "available": False,
                "device_count": 0,
                "devices": [],
                "cuda_version": None,
                "message": "PyTorch is not installed; GPU health is unavailable.",
            }
        import torch

        if not torch.cuda.is_available():
            return {
                "available": False,
                "device_count": 0,
                "devices": [],
                "cuda_version": getattr(torch.version, "cuda", None),
                "message": "CUDA is not available on this host.",
            }
        devices: List[Dict[str, Any]] = []
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            total_mb = round(properties.total_memory / (1024 ** 2), 1)
            used_mb: Optional[float] = None
            try:  # pragma: no cover - depends on driver
                used_mb = round(torch.cuda.memory_reserved(index) / (1024 ** 2), 1)
            except Exception:  # noqa: BLE001
                used_mb = None
            devices.append(
                {
                    "index": index,
                    "name": properties.name,
                    "memory_total_mb": total_mb,
                    "memory_used_mb": used_mb,
                    "utilization": None,
                }
            )
        return {
            "available": True,
            "device_count": len(devices),
            "devices": devices,
            "cuda_version": getattr(torch.version, "cuda", None),
            "message": None,
        }

    def loaded_count(self) -> int:
        return len(loaded_model_ids())

    def status(self) -> Dict[str, Any]:
        return {
            "models_loaded": self.loaded_count(),
            "torch_available": model_registry.torch_available(),
            "available_capabilities": self.deps().available(),
        }


__all__ = ["ModelService"]
