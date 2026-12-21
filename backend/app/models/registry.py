"""Custom-model registry and readiness reporting.

The registry is a *read-only* view over the per-model manifests written under
``saved_models/<model_id>/manifest.json`` (see
:mod:`src.ml.registry_manifest`). The backend never trains models; it only
reports what exists.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ml.registry_manifest import (
    CUSTOM_MODEL_IDS,
    ModelManifest,
    build_registry,
    load_manifest,
)
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

_logger = get_logger(__name__)

#: Model ids managed by the project (order is stable and user-facing).
MODEL_IDS: tuple[str, ...] = tuple(CUSTOM_MODEL_IDS)

#: Human-readable purpose for each model id.
MODEL_PURPOSES: Dict[str, str] = {
    "claim_verifier": "Fused multimodal factual claim verification (SUPPORTED/CONTRADICTED/INSUFFICIENT).",
    "claim_verifier_hallusionbench": "Claim verifier variant trained on HallusionBench.",
    "claim_verifier_visual_genome": "Claim verifier variant trained on Visual Genome.",
    "hallucination_classifier": "Multi-label hallucination-category classifier.",
    "uncertainty_classifier": "Answerability / abstention estimator.",
    "grounding_verifier": "Region-level grounding-reliability classifier.",
    "grounding_verifier_hallu_data": "Grounding-reliability variant trained on HalluSegBench.",
    "video_verifier": "Temporal video claim-verification network.",
    "video_verifier_msrvtt": "Video verifier variant trained on MSR-VTT.",
    "video_verifier_msvd_qa": "Video verifier variant trained on MSVD-QA.",
}


def torch_available() -> bool:
    """True when PyTorch is importable in this environment."""

    return importlib.util.find_spec("torch") is not None


def _architecture_name(model_id: str) -> Optional[str]:
    try:
        config = load_config("models")
    except Exception:  # noqa: BLE001 - config is best-effort for presentation
        return None
    value = config.get(f"custom_models.{model_id}.architecture")
    return str(value) if value else None


def _enrich(manifest: Dict[str, Any], model_id: str, root: Optional[str]) -> Dict[str, Any]:
    """Add presentation/readiness fields to a raw manifest dict (never fabricate)."""

    enriched = dict(manifest)
    enriched.setdefault("purpose", MODEL_PURPOSES.get(model_id))
    enriched.setdefault("architecture", _architecture_name(model_id))
    state = str(manifest.get("state", "NOT_PREPARED"))
    enriched["training_status"] = state
    enriched["readiness"] = _readiness_state(state, model_id, root)
    artifact_dir = get_paths(root).model_dir(model_id)
    total = 0
    if artifact_dir.exists():
        for item in artifact_dir.rglob("*"):
            if item.is_file():
                try:
                    total += item.stat().st_size
                except OSError:  # pragma: no cover - defensive
                    continue
    enriched["artifact_size_bytes"] = total or None
    return enriched


def _readiness_state(state: str, model_id: str, root: Optional[str]) -> str:
    """Derive a readiness label from manifest state + artifact presence."""

    if not torch_available():
        return "MISSING_TORCH"
    from backend.app.models.loader import artifacts_present

    if state in {"READY", "LOADED", "TRAINED"} or artifacts_present(model_id, root=root):
        return "READY"
    return state


def registry_snapshot(root: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    """Return the combined registry snapshot, enriched for presentation."""

    raw = build_registry(list(MODEL_IDS), root=root)
    return {model_id: _enrich(manifest, model_id, root) for model_id, manifest in raw.items()}


def list_manifests(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return enriched manifests as a list in stable model-id order."""

    snapshot = registry_snapshot(root)
    return [snapshot[model_id] for model_id in MODEL_IDS if model_id in snapshot]


def get_manifest(model_id: str, root: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Return an enriched manifest for ``model_id`` (or ``None`` when unknown)."""

    if model_id not in MODEL_IDS:
        return None
    manifest: Optional[ModelManifest] = load_manifest(model_id, root=root)
    data = manifest.to_dict() if manifest is not None else ModelManifest(model_id=model_id).to_dict()
    return _enrich(data, model_id, root)


def readiness(root: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return per-model readiness records."""

    from backend.app.models.loader import artifacts_present

    records: List[Dict[str, Any]] = []
    snapshot = registry_snapshot(root)
    for model_id in MODEL_IDS:
        manifest = snapshot.get(model_id, {"state": "NOT_PREPARED"})
        missing: List[str] = []
        if not torch_available():
            missing.append("torch")
        present = artifacts_present(model_id, root=root)
        if not present:
            missing.append("artifacts")
        ready = present and torch_available()
        detail = manifest.get("readiness")
        records.append(
            {
                "model_id": model_id,
                "ready": bool(ready),
                "state": manifest.get("state", "NOT_PREPARED"),
                "detail": detail,
                "missing_dependencies": missing,
            }
        )
    return records


def model_dir(model_id: str, root: Optional[str] = None) -> Path:
    """Return the artifact directory for ``model_id``."""

    return get_paths(root).model_dir(model_id)


__all__ = [
    "MODEL_IDS",
    "MODEL_PURPOSES",
    "torch_available",
    "registry_snapshot",
    "list_manifests",
    "get_manifest",
    "readiness",
    "model_dir",
]
