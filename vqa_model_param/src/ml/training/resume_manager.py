"""Resume decision logic.

Given the current run configuration and the on-disk checkpoints, decides exactly
what training should do:

* **fresh**  — no usable checkpoint; start from scratch.
* **resume** — Scenario A: continue from ``completed_epoch + 1``.
* **extend** — Scenario C: the config's ``max_epochs`` was increased; resume and
  stretch the schedule horizon rather than restarting.
* **skip**   — Scenario B: training already reached ``max_epochs``; do nothing.
* **recover**— Scenario E: ``last.pt`` is corrupt; resume from ``previous.pt``.
* **reject** — Scenario D: an incompatible architecture / feature schema / dataset
  / split change makes resuming unsafe.

Compatibility is validated *before* any state is restored, and the returned
:class:`ResumeDecision` carries the fields the trainer needs to restore exactly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from src.ml.training.checkpoint_manager import CheckpointManager
from src.utils.errors import CheckpointError
from src.utils.logging_utils import get_logger
from src.utils.paths import ProjectPaths, get_paths

_logger = get_logger(__name__)

ACTION_FRESH = "fresh"
ACTION_RESUME = "resume"
ACTION_EXTEND = "extend"
ACTION_SKIP = "skip"
ACTION_RECOVER = "recover"
ACTION_REJECT = "reject"


@dataclass
class ResumeDecision:
    """Outcome of a resume check."""

    action: str
    reason: str
    model_id: str
    start_epoch: int = 0
    completed_epoch: int = -1
    global_step: int = 0
    optimizer_step: int = 0
    batch_position: int = 0
    best_validation_metric: Optional[float] = None
    max_epochs: Optional[int] = None
    resumed: bool = False
    checkpoint_path: Optional[str] = None
    compatibility: Dict[str, Any] = field(default_factory=dict)
    problems: List[str] = field(default_factory=list)
    checkpoint_summary: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def should_train(self) -> bool:
        return self.action in {ACTION_FRESH, ACTION_RESUME, ACTION_EXTEND, ACTION_RECOVER}


class ResumeManager:
    """Compute a :class:`ResumeDecision` for a model run."""

    def __init__(
        self,
        model_id: str,
        *,
        paths: Optional[ProjectPaths] = None,
        architecture_version: Optional[str] = None,
        feature_schema_hash: Optional[str] = None,
        dataset_fingerprint: Optional[str] = None,
        split_manifest_hash: Optional[str] = None,
        training_config: Optional[Dict[str, Any]] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
    ) -> None:
        self.model_id = model_id
        self.paths = paths or get_paths()
        self.architecture_version = architecture_version
        self.feature_schema_hash = feature_schema_hash
        self.dataset_fingerprint = dataset_fingerprint
        self.split_manifest_hash = split_manifest_hash
        self.training_config = dict(training_config or {})
        self.checkpoints = checkpoint_manager or CheckpointManager(model_id, paths=self.paths)

    # ------------------------------------------------------------------ #
    def _compatibility_problems(self, checkpoint: Dict[str, Any]) -> List[str]:
        problems: List[str] = []
        if self.architecture_version and checkpoint.get("architecture_version") not in (None, self.architecture_version):
            problems.append(
                f"architecture_version changed: checkpoint={checkpoint.get('architecture_version')} "
                f"current={self.architecture_version}"
            )
        if self.feature_schema_hash and checkpoint.get("feature_schema_hash") not in (None, self.feature_schema_hash):
            problems.append("feature_schema_hash changed")
        if self.dataset_fingerprint and checkpoint.get("dataset_fingerprint") not in (None, self.dataset_fingerprint):
            problems.append("dataset_fingerprint changed")
        if self.split_manifest_hash and checkpoint.get("split_manifest_hash") not in (None, self.split_manifest_hash):
            problems.append("split_manifest_hash changed")

        stored_config = checkpoint.get("training_config") or {}
        for key in ("optimizer", "scheduler"):
            stored = stored_config.get(key)
            current = self.training_config.get(key)
            if stored is not None and current is not None and stored != current:
                problems.append(f"{key} changed: checkpoint={stored} current={current}")
        return problems

    @staticmethod
    def _summary(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
        keys = (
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
        )
        return {k: checkpoint[k] for k in keys if k in checkpoint}

    def _load_with_recovery(self) -> tuple[Optional[Dict[str, Any]], Optional[str], bool]:
        """Return (checkpoint, path, recovered)."""

        if self.checkpoints.last_path.exists():
            try:
                return self.checkpoints.load_last(), str(self.checkpoints.last_path), False
            except CheckpointError as exc:
                _logger.warning("last.pt unusable: %s", exc)
        for candidate, label in (
            (self.checkpoints.previous_path, "previous.pt"),
            (self.checkpoints.best_path, "best.pt"),
        ):
            if candidate.exists():
                try:
                    checkpoint = self.checkpoints.load(candidate)
                    _logger.warning("Recovering from %s after corruption.", label)
                    return checkpoint, str(candidate), True
                except CheckpointError as exc:  # pragma: no cover - already corrupt
                    _logger.warning("%s unusable too: %s", label, exc)
        return None, None, False

    # ------------------------------------------------------------------ #
    def decide(
        self,
        max_epochs: int,
        *,
        force_retrain: bool = False,
        resume_enabled: bool = True,
    ) -> ResumeDecision:
        """Compute the resume decision for the given ``max_epochs``."""

        if force_retrain:
            return ResumeDecision(
                action=ACTION_FRESH,
                reason="force_retrain requested",
                model_id=self.model_id,
                max_epochs=max_epochs,
            )
        if not resume_enabled:
            return ResumeDecision(
                action=ACTION_FRESH,
                reason="resume_training disabled",
                model_id=self.model_id,
                max_epochs=max_epochs,
            )
        if not self.checkpoints.exists():
            return ResumeDecision(
                action=ACTION_FRESH,
                reason="no checkpoint found",
                model_id=self.model_id,
                max_epochs=max_epochs,
            )

        checkpoint, path, recovered = self._load_with_recovery()
        if checkpoint is None:
            return ResumeDecision(
                action=ACTION_FRESH,
                reason="no loadable checkpoint (all candidates corrupt or absent)",
                model_id=self.model_id,
                max_epochs=max_epochs,
            )

        summary = self._summary(checkpoint)
        problems = self._compatibility_problems(checkpoint)
        completed_epoch = int(checkpoint.get("completed_epoch", -1))

        if problems:
            return ResumeDecision(
                action=ACTION_REJECT,
                reason="incompatible checkpoint: " + "; ".join(problems),
                model_id=self.model_id,
                completed_epoch=completed_epoch,
                max_epochs=max_epochs,
                checkpoint_path=path,
                problems=problems,
                compatibility={"compatible": False, "problems": problems},
                checkpoint_summary=summary,
            )

        base = dict(
            model_id=self.model_id,
            completed_epoch=completed_epoch,
            global_step=int(checkpoint.get("global_step", 0)),
            optimizer_step=int(checkpoint.get("optimizer_step", 0)),
            batch_position=int(checkpoint.get("batch_position", 0)),
            best_validation_metric=checkpoint.get("best_validation_metric"),
            max_epochs=max_epochs,
            checkpoint_path=path,
            compatibility={"compatible": True, "problems": []},
            checkpoint_summary=summary,
        )

        if completed_epoch >= max_epochs - 1:
            return ResumeDecision(
                action=ACTION_SKIP,
                reason=f"training already completed {completed_epoch + 1} epoch(s)",
                start_epoch=completed_epoch + 1,
                resumed=False,
                **base,
            )

        stored_max = (checkpoint.get("training_config") or {}).get("max_epochs")
        if stored_max is not None and max_epochs > int(stored_max):
            return ResumeDecision(
                action=ACTION_EXTEND,
                reason=f"max_epochs increased {stored_max} -> {max_epochs}",
                start_epoch=completed_epoch + 1,
                resumed=True,
                **base,
            )

        action = ACTION_RECOVER if recovered else ACTION_RESUME
        reason = (
            f"resuming from {path} after corruption"
            if recovered
            else f"resuming from epoch {completed_epoch + 1}"
        )
        return ResumeDecision(
            action=action,
            reason=reason,
            start_epoch=completed_epoch + 1,
            resumed=True,
            **base,
        )


__all__ = ["ResumeManager", "ResumeDecision", "ACTION_FRESH", "ACTION_RESUME", "ACTION_EXTEND", "ACTION_SKIP", "ACTION_RECOVER", "ACTION_REJECT"]
