"""Model artifact finalisation and completion verification.

``finalize_model`` turns a trained checkpoint into an inference-ready artifact
under ``saved_models/<model_id>/`` (safetensors weights + JSON sidecars +
manifest). ``verify_completion`` — also exposed as a CLI used by SLURM — checks
that the artifact exists and is valid.

Documented exit statuses for the CLI (``python -m src.ml.training.artifact_manager``):

* ``0``  ``EXIT_OK``            — artifact present, valid and marked READY/TRAINED.
* ``1``  ``EXIT_ERROR``         — error (missing inputs, unreadable files).
* ``3``  ``EXIT_CHECKPOINT_ONLY`` — no completed artifact, but a valid training
  checkpoint exists (graceful checkpoint-only termination).
* ``4``  ``EXIT_INVALID``       — artifact present but failed validation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.ml.registry_manifest import ModelManifest, save_manifest
from src.ml.training.checkpoint_manager import CheckpointManager
from src.utils.errors import CheckpointError, DependencyError, NoCapError
from src.utils.io import atomic_write_json, file_sha256
from src.utils.logging_utils import get_logger
from src.utils.paths import ProjectPaths, get_paths

_logger = get_logger(__name__)

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_CHECKPOINT_ONLY = 3
EXIT_INVALID = 4

#: Files a completed artifact must contain.
REQUIRED_ARTIFACT_FILES = (
    "model.safetensors",
    "config.json",
    "feature_schema.json",
    "label_mapping.json",
    "preprocessing.json",
    "calibration.json",
    "metrics.json",
    "training_history.json",
    "manifest.json",
)


def _require_safetensors() -> Any:
    try:
        from safetensors.torch import save_file
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "safetensors is required to write inference weights.",
            hint="Install safetensors>=0.4.",
        ) from exc
    return save_file


def _to_serialisable(obj: Any) -> Any:
    """Coerce dataclasses / torch tensors / feature schemas into plain types."""

    if obj is None:
        return None
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: _to_serialisable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_serialisable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)):
        return obj
    try:
        import numpy as np

        if isinstance(obj, np.generic):
            return obj.item()
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except Exception:  # pragma: no cover - numpy optional
        pass
    return str(obj)


def finalize_model(
    model_id: str,
    *,
    paths: Optional[ProjectPaths] = None,
    metrics: Optional[Dict[str, float]] = None,
    training_history: Optional[List[Dict[str, Any]]] = None,
    calibration: Optional[Dict[str, Any]] = None,
    label_mapping: Optional[Dict[str, Any]] = None,
    preprocessing: Optional[Dict[str, Any]] = None,
    feature_schema: Any = None,
    training_config: Optional[Dict[str, Any]] = None,
    dataset_version: Optional[str] = None,
    dataset_fingerprint: Optional[str] = None,
    split_manifest_hash: Optional[str] = None,
    architecture_version: Optional[str] = None,
    state: str = "READY",
    extra_config: Optional[Dict[str, Any]] = None,
    checkpoint_model_id: Optional[str] = None,
    foundation_model_dependencies: Optional[List[str]] = None,
) -> Path:
    """Write the inference artifacts for ``model_id`` from its best checkpoint."""

    save_file = _require_safetensors()
    paths = paths or get_paths()
    model_dir = paths.model_dir(model_id)
    model_dir.mkdir(parents=True, exist_ok=True)

    checkpoints = CheckpointManager(checkpoint_model_id or model_id, paths=paths)
    try:
        checkpoint = checkpoints.load_best()
        source = "best.pt"
    except CheckpointError:
        checkpoint = checkpoints.load_latest_valid()[0]
        source = "latest-valid"

    state_dict = checkpoint.get("model_state_dict") or {}
    weights = {k: v.detach().to("cpu").contiguous().clone() for k, v in state_dict.items()}
    weight_path = model_dir / "model.safetensors"
    save_file(weights, str(weight_path))
    _logger.info("Wrote %d tensors to %s", len(weights), weight_path)

    resolved_config: Dict[str, Any] = dict(training_config or checkpoint.get("training_config") or {})
    resolved_config.update(
        {
            "model_id": model_id,
            "architecture_version": architecture_version or checkpoint.get("architecture_version"),
            "feature_schema_hash": checkpoint.get("feature_schema_hash"),
            "dataset_version": dataset_version or checkpoint.get("dataset_version"),
            "dataset_fingerprint": dataset_fingerprint or checkpoint.get("dataset_fingerprint"),
            "split_manifest_hash": split_manifest_hash or checkpoint.get("split_manifest_hash"),
            "source_checkpoint": source,
        }
    )
    if extra_config:
        resolved_config.update(extra_config)

    atomic_write_json(model_dir / "config.json", _to_serialisable(resolved_config))
    atomic_write_json(
        model_dir / "feature_schema.json",
        _to_serialisable(feature_schema) if feature_schema is not None else {},
    )
    atomic_write_json(model_dir / "label_mapping.json", _to_serialisable(label_mapping) or {})
    atomic_write_json(model_dir / "preprocessing.json", _to_serialisable(preprocessing) or {})
    atomic_write_json(model_dir / "calibration.json", _to_serialisable(calibration) or {})
    atomic_write_json(model_dir / "metrics.json", _to_serialisable(metrics) or {})
    atomic_write_json(
        model_dir / "training_history.json",
        _to_serialisable(training_history or checkpoint.get("training_history")) or [],
    )

    manifest = ModelManifest(
        model_id=model_id,
        architecture=resolved_config.get("architecture"),
        artifact_location=str(model_dir),
        state=state,
        training_config=resolved_config,
        dataset_version=resolved_config.get("dataset_version"),
        dataset_fingerprint=resolved_config.get("dataset_fingerprint"),
        feature_schema=_to_serialisable(feature_schema) if feature_schema is not None else None,
        feature_schema_hash=checkpoint.get("feature_schema_hash"),
        split_manifest_hash=resolved_config.get("split_manifest_hash"),
        validation_metrics=metrics,
        calibration_status=(calibration or {}).get("method") if calibration else None,
        foundation_model_dependencies=foundation_model_dependencies,
        file_checksum=file_sha256(weight_path),
        last_completed_epoch=checkpoint.get("completed_epoch"),
        global_training_step=checkpoint.get("global_step"),
    )
    manifest.touch_now()
    save_manifest(manifest, root=paths.root)
    return model_dir


def verify_completion(
    model_id: str,
    *,
    artifact_root: Optional[str | Path] = None,
    paths: Optional[ProjectPaths] = None,
) -> Dict[str, Any]:
    """Return a structured report on whether ``model_id`` is a valid artifact."""

    paths = paths or get_paths()
    base = Path(artifact_root) if artifact_root is not None else paths.model_dir(model_id).parent
    model_dir = base / model_id
    report: Dict[str, Any] = {"model_id": model_id, "model_dir": str(model_dir), "status": "missing", "problems": []}

    if not model_dir.exists():
        report["problems"].append("model directory does not exist")
    else:
        missing = [name for name in REQUIRED_ARTIFACT_FILES if not (model_dir / name).exists()]
        if missing:
            report["problems"].append(f"missing files: {missing}")

        manifest_path = model_dir / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                report["manifest_state"] = manifest.get("state")
                if manifest.get("state") not in {"READY", "TRAINED"}:
                    report["problems"].append(
                        f"manifest state '{manifest.get('state')}' is not READY/TRAINED"
                    )
            except Exception as exc:  # pragma: no cover - defensive
                report["problems"].append(f"manifest unreadable: {exc}")

        weight_path = model_dir / "model.safetensors"
        if weight_path.exists() and weight_path.stat().st_size == 0:
            report["problems"].append("model.safetensors is empty")

    if not report["problems"]:
        report["status"] = "complete"
        return report

    # Distinguish a graceful checkpoint-only termination from a hard failure.
    checkpoints = CheckpointManager(model_id, paths=paths)
    if checkpoints.exists():
        report["status"] = "checkpoint_only"
        return report

    report["status"] = "invalid" if model_dir.exists() else "missing"
    return report


def _status_to_exit_code(status: str) -> int:
    return {
        "complete": EXIT_OK,
        "checkpoint_only": EXIT_CHECKPOINT_ONLY,
        "invalid": EXIT_INVALID,
        "missing": EXIT_ERROR,
    }.get(status, EXIT_ERROR)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point (used by SLURM completion checks)."""

    parser = argparse.ArgumentParser(description="Finalize/verify NO-CAP AI model artifacts.")
    parser.add_argument("--model-id", required=True, help="model id, e.g. claim_verifier")
    parser.add_argument("--artifact-root", default=None, help="root dir containing <model_id>/")
    parser.add_argument(
        "--verify-completion",
        action="store_true",
        help="verify a completed artifact exists and is valid (default action)",
    )
    args = parser.parse_args(argv)

    try:
        report = verify_completion(args.model_id, artifact_root=args.artifact_root)
    except NoCapError as exc:
        print(json.dumps(exc.to_dict(), indent=2))
        return EXIT_ERROR
    print(json.dumps(report, indent=2))
    return _status_to_exit_code(report["status"])


if __name__ == "__main__":  # pragma: no cover - CLI
    sys.exit(main())


__all__ = [
    "finalize_model",
    "verify_completion",
    "main",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_CHECKPOINT_ONLY",
    "EXIT_INVALID",
    "REQUIRED_ARTIFACT_FILES",
]
