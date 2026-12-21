"""Inference subsystem: load a trained artifact and predict.

Each inference class loads the safetensors weights and JSON sidecars written by
:func:`~src.ml.training.artifact_manager.finalize_model`, rebuilds the matching
architecture from the persisted :class:`~src.ml.features.feature_schema.FeatureSchema`
and exposes ``predict(...)``. Loading is lazy and raises
:class:`~src.utils.errors.ModelNotReadyError` when the artifact is absent or
incomplete. ``torch`` / ``safetensors`` are imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from src.ml.architectures import get_architecture
from src.ml.features.feature_schema import FeatureSchema
from src.ml.training.mixed_precision import resolve_device
from src.utils.errors import DependencyError, ModelNotReadyError
from src.utils.io import read_json
from src.utils.logging_utils import get_logger
from src.utils.paths import ProjectPaths, get_paths

_logger = get_logger(__name__)

#: Files that must exist for an artifact to be loadable.
REQUIRED_ARTIFACT_FILES: tuple[str, ...] = (
    "model.safetensors",
    "config.json",
    "feature_schema.json",
)


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required for inference.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


class BaseInference:
    """Shared artifact loading + forward plumbing for all inference classes."""

    #: Overridden by subclasses.
    model_id: str = ""
    task: str = "single_label"
    labels: Sequence[str] = ()
    #: Artifact version reported in evidence/manifests (from ``config.json``).
    model_version: str = "0.1.0"

    def __init__(
        self,
        *,
        paths: Optional[ProjectPaths] = None,
        device: str = "auto",
        model_dir: Optional[str | Path] = None,
        strict: bool = True,
    ) -> None:
        if not self.model_id:
            raise ModelNotReadyError("Inference class has no model_id configured.")
        self.paths = paths or get_paths()
        self.device_pref = device
        self.model_dir = Path(model_dir) if model_dir is not None else self.paths.model_dir(self.model_id)
        self.strict = bool(strict)
        self.device = "cpu"
        self.model: Any = None
        self.feature_schema: Optional[FeatureSchema] = None
        self.raw_config: Dict[str, Any] = {}
        self.calibration: Dict[str, Any] = {}
        self.label_mapping: Dict[str, Any] = {}
        self.loaded = False

    # ------------------------------------------------------------------ #
    def is_ready(self) -> bool:
        """Return True when the artifact files needed to load are present."""

        return all((self.model_dir / name).exists() for name in REQUIRED_ARTIFACT_FILES)

    def _check_ready(self) -> None:
        if not self.model_dir.exists():
            raise ModelNotReadyError(
                f"No artifact directory for model '{self.model_id}' at {self.model_dir}.",
                hint="Train the model first (see src/ml/training/artifact_manager.py).",
                context={"model_id": self.model_id, "model_dir": str(self.model_dir)},
            )
        missing = [name for name in REQUIRED_ARTIFACT_FILES if not (self.model_dir / name).exists()]
        if missing:
            raise ModelNotReadyError(
                f"Artifact for '{self.model_id}' is incomplete (missing: {missing}).",
                hint="Re-run finalize_model to regenerate the artifact sidecars.",
                context={"model_id": self.model_id, "missing": missing},
            )

    def _load_weights(self) -> Mapping[str, Any]:
        try:
            from safetensors.torch import load_file
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "safetensors is required to load inference weights.",
                hint="Install safetensors>=0.4.",
            ) from exc
        return load_file(str(self.model_dir / "model.safetensors"))

    def _optional_json(self, name: str) -> Dict[str, Any]:
        path = self.model_dir / name
        if not path.exists():
            return {}
        try:
            data = read_json(path)
        except Exception as exc:  # pragma: no cover - defensive
            _logger.warning("Could not read %s: %s", path, exc)
            return {}
        return data if isinstance(data, dict) else {}

    def load(self) -> "BaseInference":
        """Load the artifact (idempotent). Returns ``self`` for chaining."""

        if self.loaded:
            return self
        self._check_ready()
        self.raw_config = self._optional_json("config.json")
        self.model_version = str(self.raw_config.get("model_version") or self.model_version)
        schema_data = self._optional_json("feature_schema.json")
        self.feature_schema = FeatureSchema.from_dict(schema_data) if schema_data else FeatureSchema()
        self.label_mapping = self._optional_json("label_mapping.json")
        self.calibration = self._optional_json("calibration.json")

        self.device = resolve_device(self.device_pref)
        architecture = get_architecture(self.model_id)
        self.model = architecture.from_feature_schema(self.feature_schema, **self.raw_config)
        weights = self._load_weights()
        try:
            self.model.load_state_dict(dict(weights), strict=self.strict)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Stored weights do not match architecture for '{self.model_id}': {exc}",
                hint="Retrain or use a matching feature schema.",
                context={"model_id": self.model_id},
            ) from exc
        self.model.to(self.device)
        self.model.eval()
        self.loaded = True
        _logger.info("Loaded inference model '%s' on %s.", self.model_id, self.device)
        return self

    # ------------------------------------------------------------------ #
    def _ensure_loaded(self) -> None:
        if not self.loaded:
            self.load()

    def _tensor(self, value: Any, dtype: Any = None) -> Any:
        torch = _require_torch()
        if torch.is_tensor(value):
            tensor = value
        else:
            tensor = torch.as_tensor(value)
        if dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(dtype)
        return tensor.to(self.device)

    def _prepare_features(self, features: Mapping[str, Any]) -> Dict[str, Any]:
        torch = _require_torch()
        prepared: Dict[str, Any] = {}
        for key, value in features.items():
            if value is None:
                continue
            if torch.is_tensor(value):
                prepared[key] = value.to(self.device)
            else:
                prepared[key] = torch.as_tensor(value).to(self.device)
        return prepared

    def _run(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Run the model forward pass under ``torch.no_grad``."""

        self._ensure_loaded()
        torch = _require_torch()
        prepared = self._prepare_features(features)
        prepared_kwargs = {k: (self._tensor(v) if v is not None else None) for k, v in kwargs.items()}
        with torch.no_grad():
            return self.model(prepared, **prepared_kwargs)

    def _calibrated_probabilities(self, logits: Any) -> Any:
        """Apply temperature scaling from ``calibration.json`` when available."""

        torch = _require_torch()
        temperature = self.calibration.get("temperature") if isinstance(self.calibration, dict) else None
        if temperature and float(temperature) > 0:
            return torch.softmax(logits / float(temperature), dim=-1)
        return torch.softmax(logits, dim=-1)

    # ------------------------------------------------------------------ #
    def predict(self, features: Mapping[str, Any], **kwargs: Any) -> Dict[str, Any]:
        """Generic prediction returning raw probabilities (subclasses decode labels)."""

        output = self._run(features, **kwargs)
        probabilities = output.get("probabilities")
        if probabilities is None:
            probabilities = self._calibrated_probabilities(output["logits"])
        return {
            "logits": output["logits"].tolist(),
            "probabilities": probabilities.tolist(),
        }

    def describe(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "task": self.task,
            "labels": list(self.labels),
            "model_dir": str(self.model_dir),
            "loaded": self.loaded,
            "device": self.device,
            "ready": self.is_ready(),
        }


# ---- concrete inference classes (imported last to avoid cycles) ---------- #
from src.ml.inference.claim_inference import ClaimInference  # noqa: E402
from src.ml.inference.grounding_inference import GroundingInference  # noqa: E402
from src.ml.inference.hallucination_inference import HallucinationInference  # noqa: E402
from src.ml.inference.uncertainty_inference import UncertaintyInference  # noqa: E402
from src.ml.inference.video_inference import VideoInference  # noqa: E402

__all__ = [
    "BaseInference",
    "ClaimInference",
    "HallucinationInference",
    "UncertaintyInference",
    "GroundingInference",
    "VideoInference",
    "REQUIRED_ARTIFACT_FILES",
]
