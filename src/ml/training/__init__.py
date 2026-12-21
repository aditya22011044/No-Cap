"""Training subsystem: loop, checkpoints, resume, factories and artifacts.

Public surface used by notebooks / SLURM scripts:

* :class:`~src.ml.training.trainer.Trainer` — the training loop and orchestrator.
* :class:`~src.ml.training.checkpoint_manager.CheckpointManager` — atomic,
  corruption-tolerant checkpoints.
* :class:`~src.ml.training.resume_manager.ResumeManager` — resume decisions for
  Scenarios A/B/C/D/E.
* optimizer / scheduler / mixed-precision factories, early stopping, metric
  logging and graceful-stop handling.
* :func:`~src.ml.training.artifact_manager.finalize_model` and
  :func:`~src.ml.training.artifact_manager.verify_completion` for artifacts.
"""

from __future__ import annotations

from src.ml.training.artifact_manager import (
    EXIT_CHECKPOINT_ONLY,
    EXIT_ERROR,
    EXIT_INVALID,
    EXIT_OK,
    REQUIRED_ARTIFACT_FILES,
    finalize_model,
    verify_completion,
)
from src.ml.training.checkpoint_manager import (
    CHECKPOINT_FIELDS,
    CHECKPOINT_SCHEMA_VERSION,
    CheckpointManager,
)
from src.ml.training.early_stopping import EarlyStopping
from src.ml.training.metrics_logger import MetricsLogger
from src.ml.training.mixed_precision import (
    MixedPrecision,
    build_mixed_precision,
    resolve_device,
    select_precision,
)
from src.ml.training.optimizer_factory import build_optimizer, optimizer_name
from src.ml.training.resume_manager import (
    ACTION_EXTEND,
    ACTION_FRESH,
    ACTION_RECOVER,
    ACTION_REJECT,
    ACTION_RESUME,
    ACTION_SKIP,
    ResumeDecision,
    ResumeManager,
)
from src.ml.training.scheduler_factory import (
    build_scheduler,
    is_metric_scheduler,
    recompute_horizon,
    scheduler_name,
)
from src.ml.training.signal_handler import (
    STOP_FILE_ENV,
    StopController,
    get_stop_file,
    is_stop_requested,
)
from src.ml.training.trainer import Trainer, train_model
from src.ml.training.training_state import TrainingState

__all__ = [
    # trainer
    "Trainer",
    "train_model",
    # state / checkpoint / resume
    "TrainingState",
    "CheckpointManager",
    "CHECKPOINT_SCHEMA_VERSION",
    "CHECKPOINT_FIELDS",
    "ResumeManager",
    "ResumeDecision",
    "ACTION_FRESH",
    "ACTION_RESUME",
    "ACTION_EXTEND",
    "ACTION_SKIP",
    "ACTION_RECOVER",
    "ACTION_REJECT",
    # factories
    "build_optimizer",
    "optimizer_name",
    "build_scheduler",
    "scheduler_name",
    "is_metric_scheduler",
    "recompute_horizon",
    "MixedPrecision",
    "build_mixed_precision",
    "resolve_device",
    "select_precision",
    # loop support
    "EarlyStopping",
    "MetricsLogger",
    "StopController",
    "get_stop_file",
    "is_stop_requested",
    "STOP_FILE_ENV",
    # artifacts
    "finalize_model",
    "verify_completion",
    "REQUIRED_ARTIFACT_FILES",
    "EXIT_OK",
    "EXIT_ERROR",
    "EXIT_CHECKPOINT_ONLY",
    "EXIT_INVALID",
]
