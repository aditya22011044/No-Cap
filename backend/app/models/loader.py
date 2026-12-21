"""Lazy loader for the custom NO-CAP AI models.

The backend **never trains** and **never downloads**. This module maps a
``model_id`` (including dataset-specific variants) to its inference class,
reports whether the on-disk artifact is complete, and loads it lazily on first
use. When ``torch`` is absent or the artifact is incomplete the loader raises
:class:`ModelNotReadyError` with a hint that points at the training pipeline.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ml.inference import REQUIRED_ARTIFACT_FILES
from src.ml.registry_manifest import VARIANT_BASE_MODEL
from src.utils.errors import DependencyError, ModelNotReadyError
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

_logger = get_logger(__name__)

#: ``model_id`` -> (module path, class name) of its inference wrapper.
_BASE_INFERENCE_CLASSES: Dict[str, tuple[str, str]] = {
    "claim_verifier": ("src.ml.inference.claim_inference", "ClaimInference"),
    "hallucination_classifier": ("src.ml.inference.hallucination_inference", "HallucinationInference"),
    "uncertainty_classifier": ("src.ml.inference.uncertainty_inference", "UncertaintyInference"),
    "grounding_verifier": ("src.ml.inference.grounding_inference", "GroundingInference"),
    "video_verifier": ("src.ml.inference.video_inference", "VideoInference"),
}

#: Every loadable id, including dataset-specific variants that reuse the base class.
_INFERENCE_CLASSES: Dict[str, tuple[str, str]] = {
    **_BASE_INFERENCE_CLASSES,
    **{variant: _BASE_INFERENCE_CLASSES[base] for variant, base in VARIANT_BASE_MODEL.items()},
}

#: In-process cache of loaded inference objects, keyed by ``model_id``.
_LOADED: Dict[str, Any] = {}


def torch_available() -> bool:
    """True when PyTorch is importable in this environment."""

    return importlib.util.find_spec("torch") is not None


def artifact_dir(model_id: str, *, root: Optional[str] = None) -> Path:
    """Return the artifact directory for ``model_id``."""

    return get_paths(root).model_dir(model_id)


def artifacts_present(model_id: str, *, root: Optional[str] = None) -> bool:
    """True when every required artifact file exists for ``model_id``.

    This is a *strict* file check (weights + config + feature schema). It never
    reports readiness based on a manifest alone, so a manifest without weights
    cannot masquerade as a usable model.
    """

    directory = artifact_dir(model_id, root=root)
    if not directory.is_dir():
        return False
    return all((directory / name).is_file() for name in REQUIRED_ARTIFACT_FILES)


def missing_artifacts(model_id: str, *, root: Optional[str] = None) -> List[str]:
    """Return the list of required artifact files that are absent."""

    directory = artifact_dir(model_id, root=root)
    if not directory.is_dir():
        return list(REQUIRED_ARTIFACT_FILES)
    return [name for name in REQUIRED_ARTIFACT_FILES if not (directory / name).is_file()]


def _inference_class(model_id: str) -> Any:
    entry = _INFERENCE_CLASSES.get(model_id)
    if entry is None:
        raise ModelNotReadyError(
            f"Unknown custom model '{model_id}'.",
            hint=f"Known model ids: {sorted(_INFERENCE_CLASSES)}.",
            context={"model_id": model_id},
        )
    module_name, class_name = entry
    import importlib

    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def load_model(model_id: str, *, root: Optional[str] = None, device: str = "auto") -> Any:
    """Load (and cache) the inference object for ``model_id``.

    Raises :class:`DependencyError` when torch is missing and
    :class:`ModelNotReadyError` when the artifact is incomplete.
    """

    cached = _LOADED.get(model_id)
    if cached is not None:
        return cached

    if not torch_available():
        raise DependencyError(
            "PyTorch is required to load trained models.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
            context={"model_id": model_id},
        )
    if not artifacts_present(model_id, root=root):
        raise ModelNotReadyError(
            f"Model '{model_id}' has no complete artifact.",
            hint=(
                "Train the model first, then retry. The backend never auto-trains "
                "(see docs/TRAINING_GUIDE.md)."
            ),
            context={"model_id": model_id, "missing": missing_artifacts(model_id, root=root)},
        )

    inference_cls = _inference_class(model_id)
    model_dir = artifact_dir(model_id, root=root) if model_id in VARIANT_BASE_MODEL else None
    instance = inference_cls(paths=get_paths(root), device=device, model_dir=model_dir)
    instance.load()
    if model_id in VARIANT_BASE_MODEL:
        # The variant shares the base architecture/inference class; report its own id.
        instance.model_id = model_id
    _LOADED[model_id] = instance
    return instance


def is_loaded(model_id: str) -> bool:
    return model_id in _LOADED


def loaded_model_ids() -> List[str]:
    return sorted(_LOADED)


def unload_all() -> None:
    """Drop all cached inference objects (used by tests / memory management)."""

    _LOADED.clear()


def model_status(model_id: str, *, root: Optional[str] = None) -> Dict[str, Any]:
    """Return a non-loading status record for ``model_id``."""

    return {
        "model_id": model_id,
        "torch_available": torch_available(),
        "artifacts_present": artifacts_present(model_id, root=root),
        "missing_artifacts": missing_artifacts(model_id, root=root),
        "loaded": is_loaded(model_id),
        "artifact_dir": str(artifact_dir(model_id, root=root)),
    }


__all__ = [
    "torch_available",
    "artifact_dir",
    "artifacts_present",
    "missing_artifacts",
    "load_model",
    "is_loaded",
    "loaded_model_ids",
    "unload_all",
    "model_status",
]
