"""Per-model manifest and combined registry — the CONTRACT for the backend.

Each trained (or not-yet-trained) model owns an independent ``manifest.json`` under
``saved_models/<model_id>/``. The backend never trains models; it only reads these
manifests to report readiness. A combined registry is produced by reading the
individual manifests (avoiding unsafe concurrent writes to a shared file).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.utils.io import atomic_write_json, read_json
from src.utils.paths import get_paths
from src.verification.taxonomy import MODEL_STATES

ModelState = str  # one of MODEL_STATES

#: Canonical custom model ids (base models first, then dataset-specific variants).
CUSTOM_MODEL_IDS: Tuple[str, ...] = (
    "claim_verifier",
    "claim_verifier_hallusionbench",
    "claim_verifier_visual_genome",
    "hallucination_classifier",
    "uncertainty_classifier",
    "grounding_verifier",
    "grounding_verifier_hallu_data",
    "video_verifier",
    "video_verifier_msrvtt",
    "video_verifier_msvd_qa",
)

#: Dataset-specific variant id -> base model id (shared architecture + inference).
VARIANT_BASE_MODEL: Dict[str, str] = {
    "claim_verifier_hallusionbench": "claim_verifier",
    "claim_verifier_visual_genome": "claim_verifier",
    "grounding_verifier_hallu_data": "grounding_verifier",
    "video_verifier_msrvtt": "video_verifier",
    "video_verifier_msvd_qa": "video_verifier",
}


@dataclass
class ModelManifest:
    """Independent manifest describing one custom model's artifact state."""

    model_id: str
    model_version: str = "0.1.0"
    architecture: Optional[str] = None
    artifact_location: Optional[str] = None
    state: str = "NOT_PREPARED"
    training_config: Optional[Dict[str, Any]] = None
    dataset_version: Optional[str] = None
    dataset_fingerprint: Optional[str] = None
    feature_schema: Optional[Dict[str, Any]] = None
    feature_schema_hash: Optional[str] = None
    split_manifest_hash: Optional[str] = None
    validation_metrics: Optional[Dict[str, float]] = None
    calibration_status: Optional[str] = None
    foundation_model_dependencies: Optional[List[str]] = None
    file_checksum: Optional[str] = None
    training_timestamp: Optional[str] = None
    last_completed_epoch: Optional[int] = None
    global_training_step: Optional[int] = None
    compatibility: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # ------------------------------------------------------------------ #
    def validate(self) -> List[str]:
        problems: List[str] = []
        if self.state not in MODEL_STATES:
            problems.append(f"Invalid state '{self.state}'. Allowed: {MODEL_STATES}")
        return problems

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ModelManifest":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})

    def save(self, path: str | Path) -> Path:
        return atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: str | Path) -> "ModelManifest":
        return cls.from_dict(read_json(path))

    def touch_now(self) -> None:
        self.training_timestamp = datetime.now(timezone.utc).isoformat()


def save_manifest(manifest: ModelManifest, *, root: str | Path | None = None) -> Path:
    """Persist a manifest to ``saved_models/<model_id>/manifest.json``."""

    paths = get_paths(root)
    target = paths.model_dir(manifest.model_id) / "manifest.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    return manifest.save(target)


def load_manifest(model_id: str, *, root: str | Path | None = None) -> Optional[ModelManifest]:
    paths = get_paths(root)
    path = paths.model_dir(model_id) / "manifest.json"
    if not path.exists():
        return None
    return ModelManifest.load(path)


def build_registry(
    model_ids: Optional[List[str]] = None, *, root: str | Path | None = None
) -> Dict[str, Dict[str, Any]]:
    """Combine individual manifests into a registry snapshot."""

    if model_ids is None:
        model_ids = list(CUSTOM_MODEL_IDS)
    registry: Dict[str, Dict[str, Any]] = {}
    for model_id in model_ids:
        manifest = load_manifest(model_id, root=root)
        if manifest is None:
            registry[model_id] = ModelManifest(
                model_id=model_id, state="NOT_PREPARED"
            ).to_dict()
        else:
            registry[model_id] = manifest.to_dict()
    return registry
