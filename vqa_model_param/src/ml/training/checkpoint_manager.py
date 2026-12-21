"""Atomic, corruption-tolerant checkpoint management.

Layout under ``checkpoints/<model_id>/``::

    last.pt                 # most recent checkpoint
    best.pt                 # best validation checkpoint
    previous.pt             # one previous *valid* checkpoint (recovery)
    checkpoint_metadata.json

Saving is atomic: the object is written to a temp file in the *same* directory,
flushed and ``fsync``-ed, re-loaded and validated, and only then ``os.replace``-d
into place. If the newest checkpoint later proves corrupt, ``previous.pt`` is the
recovery source. Only fields that actually exist are stored — unavailable state
is never fabricated.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.utils.errors import CheckpointError, DependencyError, IncompatibleCheckpointError
from src.utils.io import atomic_write_json, read_json
from src.utils.logging_utils import get_logger
from src.utils.paths import ProjectPaths, get_paths

#: Bump when the checkpoint on-disk schema changes incompatibly.
CHECKPOINT_SCHEMA_VERSION = "1.0"

_logger = get_logger(__name__)

#: Fields copied verbatim when present and not ``None``.
CHECKPOINT_FIELDS: tuple[str, ...] = (
    "checkpoint_schema_version",
    "model_id",
    "architecture_version",
    "model_state_dict",
    "optimizer_state_dict",
    "scheduler_state_dict",
    "amp_scaler_state_dict",
    "completed_epoch",
    "current_epoch",
    "global_step",
    "optimizer_step",
    "batch_position",
    "best_validation_metric",
    "early_stopping_state",
    "training_history",
    "training_config",
    "feature_schema_hash",
    "dataset_version",
    "dataset_fingerprint",
    "split_manifest_hash",
    "python_random_state",
    "numpy_random_state",
    "torch_random_state",
    "cuda_random_states",
    "sampler_state",
    "streaming_cursor",
    "completed_shard_ids",
)

#: Fields that must be present for a checkpoint to be considered valid.
_REQUIRED_FIELDS = (
    "checkpoint_schema_version",
    "model_id",
    "model_state_dict",
    "completed_epoch",
    "global_step",
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required to save/load training checkpoints.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def _torch_load(path: Path, torch: Any) -> Any:
    try:
        return torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:  # pragma: no cover - older torch without weights_only
        return torch.load(str(path), map_location="cpu")


class CheckpointManager:
    """Save/load training checkpoints for one model."""

    def __init__(
        self,
        model_id: str,
        *,
        paths: Optional[ProjectPaths] = None,
        keep_previous: bool = True,
        verify_after_write: bool = True,
    ) -> None:
        self.model_id = model_id
        self.paths = paths or get_paths()
        self.dir = self.paths.checkpoint_dir(model_id)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.keep_previous = bool(keep_previous)
        self.verify_after_write = bool(verify_after_write)

    # ---- paths -------------------------------------------------------- #
    @property
    def last_path(self) -> Path:
        return self.dir / "last.pt"

    @property
    def best_path(self) -> Path:
        return self.dir / "best.pt"

    @property
    def previous_path(self) -> Path:
        return self.dir / "previous.pt"

    @property
    def metadata_path(self) -> Path:
        return self.dir / "checkpoint_metadata.json"

    def exists(self) -> bool:
        return self.last_path.exists() or self.best_path.exists() or self.previous_path.exists()

    # ---- building ----------------------------------------------------- #
    def build_checkpoint(self, **fields: Any) -> Dict[str, Any]:
        """Assemble a checkpoint dict, storing only present, non-``None`` fields."""

        checkpoint: Dict[str, Any] = {"checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION}
        for key in CHECKPOINT_FIELDS:
            if key == "checkpoint_schema_version":
                continue
            value = fields.get(key)
            if value is not None:
                checkpoint[key] = value
        if not checkpoint.get("model_id"):
            checkpoint["model_id"] = self.model_id
        if "completed_epoch" not in checkpoint:
            checkpoint["completed_epoch"] = fields.get("completed_epoch", -1)
        if "global_step" not in checkpoint:
            checkpoint["global_step"] = fields.get("global_step", 0)
        return checkpoint

    # ---- atomic write helpers ----------------------------------------- #
    def _write_atomic(self, obj: Any, path: Path) -> Path:
        torch = _require_torch()
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        try:
            torch.save(obj, str(tmp))
            with tmp.open("rb+") as fh:
                fh.flush()
                os.fsync(fh.fileno())
            if self.verify_after_write:
                reloaded = _torch_load(tmp, torch)
                self._validate(reloaded, path=tmp)
            os.replace(tmp, path)
        except BaseException:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:  # pragma: no cover - defensive
                pass
            raise
        return path

    def _validate(self, checkpoint: Any, *, path: Path) -> None:
        if not isinstance(checkpoint, dict):
            raise CheckpointError(f"Checkpoint {path} is not a dictionary.")
        missing = [key for key in _REQUIRED_FIELDS if key not in checkpoint]
        if missing:
            raise CheckpointError(f"Checkpoint {path} missing required fields: {missing}.")
        version = checkpoint.get("checkpoint_schema_version")
        if version != CHECKPOINT_SCHEMA_VERSION:
            raise IncompatibleCheckpointError(
                f"Checkpoint schema {version!r} != expected {CHECKPOINT_SCHEMA_VERSION!r} ({path}).",
                hint="Migrate the checkpoint or retrain with the current code.",
            )
        if not isinstance(checkpoint.get("model_state_dict"), dict):
            raise CheckpointError(f"Checkpoint {path} has no valid model_state_dict.")

    # ---- save --------------------------------------------------------- #
    def save(
        self,
        checkpoint: Dict[str, Any],
        *,
        is_best: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """Atomically persist ``checkpoint`` as ``last.pt`` (and ``best.pt``)."""

        self._rotate_previous()
        saved = self._write_atomic(checkpoint, self.last_path)
        if is_best:
            self._write_atomic(checkpoint, self.best_path)
        self._write_metadata(checkpoint, is_best=is_best, extra=metadata)
        return saved

    def _rotate_previous(self) -> None:
        """Move the current ``last.pt`` to ``previous.pt`` iff it is valid."""

        if not self.keep_previous or not self.last_path.exists():
            return
        if self._is_valid(self.last_path):
            try:
                os.replace(self.last_path, self.previous_path)
            except OSError as exc:  # pragma: no cover - defensive
                _logger.warning("Could not rotate previous checkpoint: %s", exc)
        else:
            _logger.warning("Current last.pt is invalid; keeping previous.pt intact.")

    def _write_metadata(
        self, checkpoint: Dict[str, Any], *, is_best: bool, extra: Optional[Dict[str, Any]] = None
    ) -> None:
        metadata: Dict[str, Any] = {
            "model_id": self.model_id,
            "saved_at": _now(),
            "is_best": bool(is_best),
            "last_path": str(self.last_path),
            "best_path": str(self.best_path),
            "previous_path": str(self.previous_path),
        }
        for key in (
            "checkpoint_schema_version",
            "architecture_version",
            "completed_epoch",
            "current_epoch",
            "global_step",
            "optimizer_step",
            "batch_position",
            "best_validation_metric",
            "feature_schema_hash",
            "dataset_version",
            "dataset_fingerprint",
            "split_manifest_hash",
        ):
            if key in checkpoint:
                metadata[key] = checkpoint[key]
        if extra:
            metadata.update(extra)
        atomic_write_json(self.metadata_path, metadata)

    # ---- load --------------------------------------------------------- #
    def _is_valid(self, path: Path) -> bool:
        try:
            self.load(path)
            return True
        except Exception:  # pragma: no cover - corruption path
            return False

    def load(self, path: Path) -> Dict[str, Any]:
        torch = _require_torch()
        if not Path(path).exists():
            raise CheckpointError(f"Checkpoint not found: {path}")
        try:
            checkpoint = _torch_load(Path(path), torch)
        except Exception as exc:
            raise CheckpointError(
                f"Failed to read checkpoint {path}: {exc}",
                hint="Fall back to previous.pt via load_latest_valid().",
            ) from exc
        self._validate(checkpoint, path=Path(path))
        return checkpoint

    def load_last(self) -> Dict[str, Any]:
        return self.load(self.last_path)

    def load_best(self) -> Dict[str, Any]:
        return self.load(self.best_path)

    def load_previous(self) -> Dict[str, Any]:
        return self.load(self.previous_path)

    def load_latest_valid(self) -> Tuple[Dict[str, Any], Path]:
        """Return the newest loadable checkpoint, falling back to ``previous.pt``."""

        for candidate in (self.last_path, self.previous_path, self.best_path):
            if not candidate.exists():
                continue
            try:
                return self.load(candidate), candidate
            except Exception as exc:  # noqa: BLE001 - try the next candidate
                _logger.warning("Checkpoint %s unusable (%s); trying next.", candidate, exc)
        raise CheckpointError(
            f"No valid checkpoint found for '{self.model_id}' under {self.dir}.",
            hint="Start a fresh run or restore an artifact backup.",
        )

    def load_metadata(self) -> Optional[Dict[str, Any]]:
        if not self.metadata_path.exists():
            return None
        return read_json(self.metadata_path)

    def list_checkpoints(self) -> List[str]:
        return sorted(str(p) for p in (self.last_path, self.best_path, self.previous_path) if p.exists())


__all__ = ["CheckpointManager", "CHECKPOINT_SCHEMA_VERSION", "CHECKPOINT_FIELDS"]
