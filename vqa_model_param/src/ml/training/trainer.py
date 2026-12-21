"""The training orchestration loop.

:class:`Trainer` ties together every other part of ``src.ml.training`` plus the
dataset/collator layer:

* automatic device + mixed-precision selection (bf16 / fp16 / fp32),
* gradient accumulation and gradient clipping,
* a resumable, deterministic sampler and mid-epoch checkpointing,
* best-model selection, metric-based early stopping and JSONL/CSV logging,
* graceful termination via signals or the ``NOCAP_STOP_FILE`` stop file, and
* exact resume (Scenarios A/B/C/D/E) through :class:`ResumeManager`.

Importing this module never touches CUDA, never starts training and never loads
weights; ``torch`` is imported lazily the moment a trainer is constructed.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from src.ml.architectures import get_architecture
from src.ml.datasets import IGNORE_INDEX, ResumableSampler, get_collator
from src.ml.features.feature_schema import FeatureSchema
from src.ml.training.checkpoint_manager import CheckpointManager
from src.ml.training.early_stopping import EarlyStopping
from src.ml.training.metrics_logger import MetricsLogger
from src.ml.training.mixed_precision import MixedPrecision, resolve_device, select_precision
from src.ml.training.optimizer_factory import build_optimizer, optimizer_name
from src.ml.training.scheduler_factory import (
    build_scheduler,
    is_metric_scheduler,
    load_scheduler_state,
    recompute_horizon,
    scheduler_name,
    scheduler_state_dict,
)
from src.ml.training.signal_handler import StopController
from src.ml.training.resume_manager import ACTION_REJECT, ACTION_SKIP, ResumeManager
from src.ml.training.training_state import TrainingState
from src.utils.errors import (
    CheckpointError,
    ConfigurationError,
    DependencyError,
    IncompatibleCheckpointError,
)
from src.utils.logging_utils import get_logger
from src.utils.paths import ProjectPaths, get_paths
from src.utils.seeds import capture_rng_state, restore_rng_state, set_global_seed

_logger = get_logger(__name__)

#: Batch keys that are labels / metadata rather than model input features.
NON_FEATURE_KEYS: frozenset[str] = frozenset(
    {
        "sample_id",
        "label",
        "has_label",
        "target",
        "label_mask",
        "gt_boxes",
        "gt_box_mask",
        "timestamps",
        "attention_mask",
        "frames_attention_mask",
        "lengths",
    }
)

#: Canonical tasks accepted by the trainer.
_TASK_ALIASES: Dict[str, str] = {
    "single_label": "single_label",
    "single-label": "single_label",
    "classification": "single_label",
    "grounding": "single_label",
    "multi_label": "multi_label",
    "multilabel": "multi_label",
    "multi-label": "multi_label",
    "video": "video",
}

#: Dataset task -> collator registry name.
_COLLATE_TASK: Dict[str, str] = {
    "single_label": "classification",
    "multi_label": "multi_label",
    "video": "video",
}


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required to train models.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


def _config_get(config: Any, key: str, default: Any) -> Any:
    if config is None:
        return default
    try:
        return config.get(key, default)
    except Exception:  # pragma: no cover - defensive
        return default


def _single_label_metrics(labels: Sequence[int], preds: Sequence[int], num_classes: int) -> Dict[str, Any]:
    """Accuracy, macro-F1 (over declared classes) and the confusion matrix."""

    classes = max(1, int(num_classes))
    cm = np.zeros((classes, classes), dtype=np.float64)
    for t, p in zip(labels, preds):
        if 0 <= int(t) < classes and 0 <= int(p) < classes:
            cm[int(t), int(p)] += 1.0
    total = cm.sum()
    accuracy = float(np.trace(cm) / total) if total else 0.0
    f1_scores: List[float] = []
    for i in range(classes):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        denom = 2.0 * tp + fp + fn
        f1_scores.append(float(2.0 * tp / denom) if denom > 0 else 0.0)
    return {
        "accuracy": accuracy,
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def _multilabel_metrics(targets: "np.ndarray", probabilities: "np.ndarray", threshold: float = 0.5) -> Dict[str, float]:
    """Macro/micro F1 for multi-label predictions at a fixed threshold."""

    target = np.asarray(targets)
    pred = (np.asarray(probabilities) >= float(threshold)).astype(np.int64)
    if target.ndim != 2 or pred.shape != target.shape:
        return {"macro_f1": 0.0, "micro_f1": 0.0}
    f1_scores: List[float] = []
    tp_total = fp_total = fn_total = 0
    for c in range(target.shape[1]):
        tp = int(((pred[:, c] == 1) & (target[:, c] == 1)).sum())
        fp = int(((pred[:, c] == 1) & (target[:, c] == 0)).sum())
        fn = int(((pred[:, c] == 0) & (target[:, c] == 1)).sum())
        denom = 2 * tp + fp + fn
        f1_scores.append(float(2 * tp / denom) if denom else 0.0)
        tp_total += tp
        fp_total += fp
        fn_total += fn
    micro_denom = 2 * tp_total + fp_total + fn_total
    micro = float(2 * tp_total / micro_denom) if micro_denom else 0.0
    return {
        "macro_f1": float(np.mean(f1_scores)) if f1_scores else 0.0,
        "micro_f1": micro,
    }


class Trainer:
    """Single-model training loop with exact resume and graceful stopping."""

    def __init__(
        self,
        model_id: str,
        model: Any,
        *,
        train_dataset: Any,
        validation_dataset: Any = None,
        collate_fn: Optional[Callable[[Sequence[Dict[str, Any]]], Dict[str, Any]]] = None,
        config: Any = None,
        paths: Optional[ProjectPaths] = None,
        feature_schema: Optional[FeatureSchema] = None,
        dataset_version: Optional[str] = None,
        dataset_fingerprint: Optional[str] = None,
        split_manifest_hash: Optional[str] = None,
        task: str = "single_label",
        device: Optional[str] = None,
        log_dir: Optional[str | Path] = None,
        calibration_hook: Optional[Callable[["Trainer"], Dict[str, Any]]] = None,
        architecture_version: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.torch = _require_torch()
        if task not in _TASK_ALIASES:
            raise ConfigurationError(
                f"Unknown training task '{task}'. Valid: {sorted(set(_TASK_ALIASES.values()))}."
            )
        self.model_id = model_id
        self.model = model
        self.train_dataset = train_dataset
        self.validation_dataset = validation_dataset
        self.config = config
        self.paths = paths or get_paths()
        self.feature_schema = feature_schema
        self.dataset_version = dataset_version
        self.dataset_fingerprint = dataset_fingerprint
        self.split_manifest_hash = split_manifest_hash
        self.task = _TASK_ALIASES[task]
        self.calibration_hook = calibration_hook
        self.architecture_version = architecture_version or getattr(model, "architecture_version", None)
        self.feature_schema_hash = feature_schema.hash() if feature_schema is not None else None
        self.num_classes = int(getattr(model, "num_classes", 0) or 0)
        self.num_categories = int(getattr(model, "num_categories", 0) or 0)

        # ---- hyper-parameters (config -> attributes) ------------------ #
        self.device_pref = device or str(_config_get(config, "device", "auto"))
        self.precision_pref = str(_config_get(config, "mixed_precision", "auto"))
        self.batch_size = int(_config_get(config, "batch_size", 32))
        self.grad_accum = max(1, int(_config_get(config, "gradient_accumulation_steps", 1)))
        self.grad_clip_norm = float(_config_get(config, "gradient_clip_norm", 0.0) or 0.0)
        self.num_workers = int(_config_get(config, "num_workers", 0))
        self.shuffle = bool(_config_get(config, "shuffle", True))
        self.seed = int(seed if seed is not None else _config_get(config, "seed", 42))
        self.save_best_model = bool(_config_get(config, "save_best_model", True))
        self.label_smoothing = float(_config_get(config, "label_smoothing", 0.0) or 0.0)
        self.checkpoint_every_steps = max(0, int(_config_get(config, "checkpoint_every_optimizer_steps", 0) or 0))
        self.checkpoint_every_minutes = max(0, int(_config_get(config, "checkpoint_every_minutes", 0) or 0))

        self.monitor_metric = str(_config_get(config, "early_stopping_metric", "val_macro_f1"))
        self.monitor_mode = str(_config_get(config, "early_stopping_mode", "max"))
        self.early = EarlyStopping(
            patience=int(_config_get(config, "early_stopping_patience", 5)),
            metric=self.monitor_metric,
            mode=self.monitor_mode,
            min_delta=float(_config_get(config, "early_stopping_min_delta", 0.0) or 0.0),
        )

        self.collate_fn = collate_fn or get_collator(_COLLATE_TASK[self.task])

        # ---- runtime objects ------------------------------------------ #
        self.checkpoints = CheckpointManager(model_id, paths=self.paths)
        default_log_dir = self.paths.artifacts / "training" / model_id
        self.metrics_logger = MetricsLogger(log_dir or default_log_dir, model_id=model_id)
        self.stop_controller = StopController()

        self.class_weights: Optional[Any] = None
        self.max_epochs = 0
        self.state = TrainingState(model_id=model_id)
        self._smoke = False
        self._smoke_batches = 4
        self._last_save_time = time.time()
        self._is_iterable = False
        self.train_sampler: Optional[ResumableSampler] = None
        self.train_loader: Any = None
        self.val_loader: Any = None
        self.optimizer: Any = None
        self.scheduler: Any = None
        self.mp: Optional[MixedPrecision] = None
        self.device = "cpu"
        self.resume_decision: Any = None
        self.calibration: Optional[Dict[str, Any]] = None
        self.training_config_snapshot: Dict[str, Any] = {}

    # ------------------------------------------------------------------ #
    @staticmethod
    def build_model(model_id: str, feature_schema: FeatureSchema, model_config: Any = None) -> Any:
        """Construct a registered architecture from a feature schema."""

        architecture = get_architecture(model_id)
        cfg = dict(model_config or {})
        return architecture.from_feature_schema(feature_schema, **cfg)

    # ------------------------------------------------------------------ #
    def _prepare_data(self) -> None:
        from torch.utils.data import DataLoader, IterableDataset

        self._is_iterable = isinstance(self.train_dataset, IterableDataset)
        pin = str(self.device).startswith("cuda")
        if self._is_iterable:
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
            )
        else:
            self.train_sampler = ResumableSampler(
                self.train_dataset, shuffle=self.shuffle, seed=self.seed
            )
            self.train_loader = DataLoader(
                self.train_dataset,
                batch_size=self.batch_size,
                sampler=self.train_sampler,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
                pin_memory=pin,
            )
        if self.validation_dataset is not None:
            self.val_loader = DataLoader(
                self.validation_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                collate_fn=self.collate_fn,
                pin_memory=pin,
            )

    def _num_batches(self, loader: Any) -> Optional[int]:
        try:
            return len(loader)
        except TypeError:  # pragma: no cover - iterable datasets
            return None

    def _estimate_train_batches(self) -> int:
        estimated = self._num_batches(self.train_loader)
        if estimated is not None:
            return estimated
        configured = _config_get(self.config, "max_train_samples", None)
        if configured and int(configured) > 0:
            return max(1, math.ceil(int(configured) / self.batch_size))
        return 1

    def _prepare_optimizer(self, max_epochs: int) -> None:
        self.model.to(self.device)
        self.optimizer = build_optimizer(self.model, self.config)
        num_batches = self._estimate_train_batches()
        steps_per_epoch = max(1, math.ceil(num_batches / self.grad_accum))
        self.scheduler = build_scheduler(
            self.optimizer, self.config, steps_per_epoch=steps_per_epoch, max_epochs=max_epochs
        )
        self._steps_per_epoch = steps_per_epoch

    def _compute_class_weights(self) -> Optional[Any]:
        if self.task != "single_label" or not self.num_classes:
            return None
        if str(_config_get(self.config, "class_weighting", "none")).lower() != "balanced":
            return None
        torch = self.torch
        counts = np.zeros(self.num_classes, dtype=np.float64)
        seen = 0
        limit = 5000
        try:
            length = len(self.train_dataset)
        except TypeError:  # pragma: no cover - iterable datasets
            return None
        for index in range(min(length, limit)):
            try:
                label = int(self.train_dataset[index].get("label", IGNORE_INDEX))
            except Exception:  # pragma: no cover - defensive
                continue
            if 0 <= label < self.num_classes:
                counts[label] += 1.0
                seen += 1
        if seen == 0:
            return None
        weights = np.ones(self.num_classes, dtype=np.float64)
        for index in range(self.num_classes):
            if counts[index] > 0:
                weights[index] = seen / (self.num_classes * counts[index])
        return torch.tensor(weights, dtype=torch.float32)

    # ------------------------------------------------------------------ #
    def _model_features(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in batch.items() if key not in NON_FEATURE_KEYS}

    def _forward(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        features = self._model_features(batch)
        if self.task == "video":
            mask = batch.get("frames_attention_mask", batch.get("attention_mask"))
            return self.model(features, timestamps=batch.get("timestamps"), attention_mask=mask)
        return self.model(features)

    def _compute_loss(self, output: Mapping[str, Any], batch: Mapping[str, Any]) -> Optional[Any]:
        from torch.nn import functional as F

        logits = output.get("logits")
        if logits is None:
            return None
        if self.task == "multi_label":
            target = batch.get("target")
            if target is None:
                return None
            return self.model.compute_loss(logits, target, batch.get("label_mask"))
        labels = batch.get("label")
        if labels is None:
            return None
        if int((labels != IGNORE_INDEX).sum()) == 0:
            return None
        return F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights,
            ignore_index=IGNORE_INDEX,
            label_smoothing=self.label_smoothing,
        )

    def _to_device(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        torch = self.torch
        moved: Dict[str, Any] = {}
        for key, value in batch.items():
            moved[key] = value.to(self.device, non_blocking=True) if torch.is_tensor(value) else value
        return moved

    def _batch_len(self, batch: Mapping[str, Any]) -> int:
        sample_ids = batch.get("sample_id")
        if isinstance(sample_ids, (list, tuple)):
            return len(sample_ids)
        return self.batch_size

    # ------------------------------------------------------------------ #
    def _should_save_mid_epoch(self) -> bool:
        if self.checkpoint_every_steps and self.state.optimizer_step % self.checkpoint_every_steps == 0:
            return True
        if self.checkpoint_every_minutes and (time.time() - self._last_save_time) >= self.checkpoint_every_minutes * 60:
            return True
        return False

    def _save_checkpoint(self, *, is_best: bool, mid_epoch: bool) -> None:
        model_state = {key: value.detach().to("cpu") for key, value in self.model.state_dict().items()}
        streaming_cursor = None
        if self._is_iterable and hasattr(self.train_dataset, "state_dict"):
            streaming_cursor = self.train_dataset.state_dict().get("streaming_cursor")
        checkpoint = self.checkpoints.build_checkpoint(
            model_id=self.model_id,
            architecture_version=self.architecture_version,
            model_state_dict=model_state,
            optimizer_state_dict=self.optimizer.state_dict(),
            scheduler_state_dict=scheduler_state_dict(self.scheduler),
            amp_scaler_state_dict=self.mp.state_dict() if self.mp is not None else None,
            completed_epoch=self.state.completed_epoch,
            current_epoch=self.state.current_epoch,
            global_step=self.state.global_step,
            optimizer_step=self.state.optimizer_step,
            batch_position=self.state.batch_position,
            best_validation_metric=self.state.best_validation_metric,
            early_stopping_state=self.early.state_dict(),
            training_history=self.state.training_history,
            training_config=self.training_config_snapshot,
            feature_schema_hash=self.feature_schema_hash,
            dataset_version=self.dataset_version,
            dataset_fingerprint=self.dataset_fingerprint,
            split_manifest_hash=self.split_manifest_hash,
            sampler_state=self.train_sampler.state_dict() if self.train_sampler is not None else None,
            streaming_cursor=streaming_cursor,
            completed_shard_ids=list(self.state.completed_shard_ids) or None,
            **capture_rng_state(),
        )
        self.checkpoints.save(
            checkpoint, is_best=is_best, metadata={"mid_epoch": mid_epoch, "epoch": self.state.current_epoch}
        )
        self._last_save_time = time.time()

    def _restore(self, checkpoint: Mapping[str, Any]) -> None:
        state_dict = checkpoint.get("model_state_dict")
        if state_dict:
            try:
                self.model.load_state_dict(state_dict)
            except Exception as exc:
                raise IncompatibleCheckpointError(
                    f"Checkpoint weights do not match architecture for '{self.model_id}': {exc}",
                    hint="Retrain or restore a matching checkpoint backup.",
                ) from exc
        if checkpoint.get("optimizer_state_dict"):
            try:
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            except Exception as exc:  # pragma: no cover - optimizer shape change
                _logger.warning("Could not restore optimizer state: %s", exc)
        load_scheduler_state(self.scheduler, checkpoint.get("scheduler_state_dict"))
        if self.mp is not None:
            self.mp.load_state_dict(checkpoint.get("amp_scaler_state_dict"))
        rng = {
            key: checkpoint[key]
            for key in ("python_random_state", "numpy_random_state", "torch_random_state", "cuda_random_states")
            if key in checkpoint
        }
        if rng:
            restore_rng_state(rng)
        self.state = TrainingState.from_dict(dict(checkpoint))
        if checkpoint.get("early_stopping_state"):
            self.early.load_state_dict(checkpoint["early_stopping_state"])
        if self.train_sampler is not None and checkpoint.get("sampler_state"):
            self.train_sampler.load_state_dict(checkpoint["sampler_state"])

    # ------------------------------------------------------------------ #
    def _train_epoch(self, epoch: int) -> tuple[float, bool]:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        count = 0
        num_batches = self._num_batches(self.train_loader)
        for batch_index, raw_batch in enumerate(self.train_loader):
            if self._smoke and batch_index >= self._smoke_batches:
                break
            batch = self._to_device(raw_batch)
            with self.mp.autocast():
                output = self._forward(batch)
                loss = self._compute_loss(output, batch)
            if loss is None:
                continue
            (loss / self.grad_accum).backward()
            total_loss += float(loss.detach())
            count += 1
            self.state.batch_position = batch_index + 1

            is_last = num_batches is not None and batch_index == num_batches - 1
            if (batch_index + 1) % self.grad_accum == 0 or is_last:
                if self.grad_clip_norm:
                    self.mp.unscale_(self.optimizer)
                    self.torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.mp.step(self.optimizer)
                self.mp.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scheduler is not None and not is_metric_scheduler(self.scheduler):
                    self.scheduler.step()
                self.state.global_step += 1
                self.state.optimizer_step += 1
                if self.train_sampler is not None:
                    self.train_sampler.advance(self._batch_len(batch))
                if self._should_save_mid_epoch():
                    self._save_checkpoint(is_best=False, mid_epoch=True)
                if self.stop_controller.stop_requested():
                    return (total_loss / max(1, count)), True
        return (total_loss / max(1, count)), False

    def _validate(self, epoch: int) -> tuple[Dict[str, Any], Optional[float]]:
        torch = self.torch
        self.model.eval()
        total_loss = 0.0
        loss_count = 0
        predictions: List[int] = []
        labels_seen: List[int] = []
        probs_all: List["np.ndarray"] = []
        targets_all: List["np.ndarray"] = []
        with torch.no_grad():
            for batch_index, raw_batch in enumerate(self.val_loader):
                if self._smoke and batch_index >= self._smoke_batches:
                    break
                batch = self._to_device(raw_batch)
                with self.mp.autocast():
                    output = self._forward(batch)
                    loss = self._compute_loss(output, batch)
                if loss is not None:
                    total_loss += float(loss.detach())
                    loss_count += 1
                if self.task == "multi_label":
                    probs_all.append(output["probabilities"].float().cpu().numpy())
                    if "target" in batch:
                        targets_all.append(batch["target"].float().cpu().numpy())
                else:
                    labels = batch.get("label")
                    if labels is None:
                        continue
                    predictions.extend(output["logits"].argmax(dim=-1).cpu().tolist())
                    labels_seen.extend(labels.cpu().tolist())

        metrics: Dict[str, Any] = {"epoch": epoch}
        if loss_count:
            metrics["val_loss"] = total_loss / loss_count
        if self.task == "multi_label":
            if probs_all and targets_all:
                scores = _multilabel_metrics(np.concatenate(targets_all), np.concatenate(probs_all))
                metrics.update({f"val_{key}": value for key, value in scores.items()})
        else:
            pairs = [(t, p) for t, p in zip(labels_seen, predictions) if t != IGNORE_INDEX]
            if pairs:
                num_classes = self.num_classes or (max(t for t, _ in pairs) + 1)
                scores = _single_label_metrics(
                    [t for t, _ in pairs], [p for _, p in pairs], num_classes
                )
                metrics.update({f"val_{key}": value for key, value in scores.items()})
        monitored = metrics.get(self.monitor_metric)
        return metrics, (float(monitored) if monitored is not None else None)

    # ------------------------------------------------------------------ #
    def fit(
        self,
        *,
        max_epochs: Optional[int] = None,
        force_retrain: Optional[bool] = None,
        resume_enabled: Optional[bool] = None,
        smoke_test: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Run (or resume) training and return a JSON-serialisable summary."""

        set_global_seed(self.seed)
        self.max_epochs = int(
            max_epochs if max_epochs is not None else _config_get(self.config, "max_epochs", 20)
        )
        force_retrain = bool(
            force_retrain if force_retrain is not None else _config_get(self.config, "force_retrain", False)
        )
        resume_enabled = bool(
            resume_enabled if resume_enabled is not None else _config_get(self.config, "resume_training", True)
        )
        self._smoke = bool(
            smoke_test if smoke_test is not None else _config_get(self.config, "smoke_test", False)
        )
        self._smoke_batches = int(_config_get(self.config, "smoke_test_batches", 4))
        if self._smoke:
            self.max_epochs = 1
            _logger.info("Smoke-test mode: 1 epoch, %d batches per split.", self._smoke_batches)

        self.device = resolve_device(self.device_pref)
        precision = select_precision(self.precision_pref, self.device)
        self.mp = MixedPrecision(self.device, precision)
        _logger.info("Training '%s' on %s (%s).", self.model_id, self.device, precision)

        self._prepare_data()
        self._prepare_optimizer(self.max_epochs)
        self.class_weights = self._compute_class_weights()
        if self.class_weights is not None:
            self.class_weights = self.class_weights.to(self.device)

        self.training_config_snapshot = {
            "model_id": self.model_id,
            "architecture_version": self.architecture_version,
            "optimizer": optimizer_name(self.config),
            "scheduler": scheduler_name(self.config),
            "max_epochs": self.max_epochs,
            "batch_size": self.batch_size,
            "learning_rate": _config_get(self.config, "learning_rate", None),
            "weight_decay": _config_get(self.config, "weight_decay", None),
            "gradient_accumulation_steps": self.grad_accum,
            "gradient_clip_norm": self.grad_clip_norm,
            "seed": self.seed,
            "task": self.task,
            "feature_schema_hash": self.feature_schema_hash,
        }

        self.resume_decision = ResumeManager(
            self.model_id,
            paths=self.paths,
            architecture_version=self.architecture_version,
            feature_schema_hash=self.feature_schema_hash,
            dataset_fingerprint=self.dataset_fingerprint,
            split_manifest_hash=self.split_manifest_hash,
            training_config=self.training_config_snapshot,
            checkpoint_manager=self.checkpoints,
        ).decide(self.max_epochs, force_retrain=force_retrain, resume_enabled=resume_enabled)
        decision = self.resume_decision
        _logger.info("Resume decision: %s (%s)", decision.action, decision.reason)

        if decision.action == ACTION_REJECT:
            raise IncompatibleCheckpointError(
                f"Cannot resume '{self.model_id}': {decision.reason}",
                hint="Set force_retrain=true to start a fresh run.",
                context={"problems": decision.problems},
            )

        self.state = TrainingState(model_id=self.model_id)
        start_epoch = 0
        resume_position = 0
        if decision.resumed:
            checkpoint = self.checkpoints.load_latest_valid()[0]
            self._restore(checkpoint)
            if decision.action == "extend":
                new_total = max(1, self._steps_per_epoch * self.max_epochs)
                recompute_horizon(self.scheduler, new_total)
            if self.state.batch_position > 0 and self.state.current_epoch == self.state.completed_epoch + 1:
                start_epoch = self.state.current_epoch
                resume_position = self.state.batch_position
            else:
                start_epoch = self.state.completed_epoch + 1

        if decision.action == ACTION_SKIP:
            _logger.info("Nothing to do: %s", decision.reason)
            return self._summary(decision, trained=False, reason="already_complete")
        if start_epoch >= self.max_epochs:
            return self._summary(decision, trained=False, reason="no_epochs_remaining")

        self.stop_controller.install()
        stopped = False
        stop_reason = "completed"
        try:
            self._last_save_time = time.time()
            for epoch in range(start_epoch, self.max_epochs):
                self.state.begin_epoch(epoch)
                if epoch == start_epoch and resume_position > 0 and decision.resumed:
                    self.state.batch_position = resume_position
                    if self._is_iterable and hasattr(self.train_dataset, "load_state_dict"):
                        self.train_dataset.load_state_dict({"streaming_cursor": self.state.streaming_cursor})
                elif self.train_sampler is not None:
                    self.train_sampler.set_epoch(epoch)

                train_loss, epoch_stopped = self._train_epoch(epoch)
                if epoch_stopped:
                    self._save_checkpoint(is_best=False, mid_epoch=True)
                    stopped = True
                    stop_reason = self.stop_controller.reason or "stop_requested"
                    _logger.warning("Graceful stop during epoch %d; checkpoint saved.", epoch)
                    break

                metrics: Dict[str, Any] = {"train_loss": train_loss}
                monitored: Optional[float] = None
                if self.val_loader is not None:
                    val_metrics, monitored = self._validate(epoch)
                    metrics.update(val_metrics)
                self.state.completed_epoch = epoch
                self.state.batch_position = 0

                if is_metric_scheduler(self.scheduler) and monitored is not None:
                    self.scheduler.step(monitored)

                improved = False
                if monitored is not None:
                    self.early.update(monitored, epoch)
                    improved = self.early.best_epoch == epoch
                    if improved:
                        self.state.best_validation_metric = float(monitored)
                        self.state.best_epoch = epoch
                metrics["global_step"] = self.state.global_step
                if self.state.best_validation_metric is not None:
                    metrics["best_validation_metric"] = self.state.best_validation_metric
                self.state.record_epoch(metrics)
                self.metrics_logger.log_epoch(epoch, metrics)

                self._save_checkpoint(is_best=bool(improved and self.save_best_model), mid_epoch=False)
                _logger.info(
                    "Epoch %d/%d — train_loss=%.4f%s",
                    epoch + 1,
                    self.max_epochs,
                    train_loss,
                    f" {self.monitor_metric}={monitored:.4f}" if monitored is not None else "",
                )

                if self.stop_controller.stop_requested():
                    stopped = True
                    stop_reason = self.stop_controller.reason or "stop_requested"
                    break
                if self.early.should_stop:
                    stopped = True
                    stop_reason = "early_stopping"
                    _logger.info("Early stopping at epoch %d.", epoch + 1)
                    break
        finally:
            self.stop_controller.restore()

        if self.calibration_hook is not None:
            self.calibration = self.calibration_hook(self)

        return self._summary(decision, trained=True, reason=stop_reason if stopped else "completed")

    # ------------------------------------------------------------------ #
    def evaluate(self) -> Dict[str, Any]:
        """Run validation on the configured validation split (no training)."""

        if self.val_loader is None:
            raise ConfigurationError("No validation dataset was provided to the trainer.")
        if self.mp is None:
            self.device = resolve_device(self.device_pref)
            self.mp = MixedPrecision(self.device, select_precision(self.precision_pref, self.device))
            self.model.to(self.device)
        metrics, _ = self._validate(self.state.current_epoch)
        return metrics

    def _summary(self, decision: Any, *, trained: bool, reason: str) -> Dict[str, Any]:
        return {
            "model_id": self.model_id,
            "action": decision.action,
            "reason": reason,
            "trained": trained,
            "completed_epoch": self.state.completed_epoch,
            "max_epochs": self.max_epochs,
            "global_step": self.state.global_step,
            "optimizer_step": self.state.optimizer_step,
            "best_validation_metric": self.state.best_validation_metric,
            "best_epoch": self.state.best_epoch,
            "monitor_metric": self.monitor_metric,
            "history": list(self.state.training_history),
            "resume_decision": decision.to_dict(),
            "calibration": self.calibration,
            "checkpoint_dir": str(self.checkpoints.dir),
        }


def train_model(
    model_id: str,
    model: Any,
    *,
    train_dataset: Any,
    validation_dataset: Any = None,
    config: Any = None,
    paths: Optional[ProjectPaths] = None,
    feature_schema: Optional[FeatureSchema] = None,
    task: str = "single_label",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Convenience wrapper: build a trainer and immediately run :meth:`Trainer.fit`."""

    trainer = Trainer(
        model_id,
        model,
        train_dataset=train_dataset,
        validation_dataset=validation_dataset,
        config=config,
        paths=paths,
        feature_schema=feature_schema,
        task=task,
        **kwargs,
    )
    return trainer.fit()


__all__ = ["Trainer", "train_model", "NON_FEATURE_KEYS"]
