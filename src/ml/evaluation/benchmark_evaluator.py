"""Benchmark evaluator — run a trained model over a dataset and score it.

The evaluator mirrors the trainer's forward conventions (per-task feature
extraction, video sequences with timestamps/masks) and dispatches to the matching
metric module. It returns a JSON-serialisable report and, optionally, writes it
to disk. ``torch`` is imported lazily.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np

from src.ml.evaluation.calibration_metrics import compute_calibration_metrics
from src.ml.evaluation.classification_metrics import compute_classification_metrics
from src.ml.evaluation.grounding_metrics import compute_grounding_metrics
from src.ml.evaluation.multilabel_metrics import compute_multilabel_metrics
from src.ml.evaluation.video_metrics import compute_video_metrics
from src.ml.training.mixed_precision import resolve_device
from src.utils.errors import ConfigurationError, DependencyError
from src.utils.io import atomic_write_json
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

NON_FEATURE_KEYS = frozenset(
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

_TASKS = {"single_label", "multi_label", "grounding", "video"}


def _require_torch() -> Any:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - dependency guard
        raise DependencyError(
            "PyTorch is required for benchmarking.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        ) from exc
    return torch


class BenchmarkEvaluator:
    """Evaluate a model over a dataset and produce a metrics report."""

    def __init__(
        self,
        model_id: str,
        *,
        task: str = "single_label",
        labels: Optional[Sequence[str]] = None,
        num_classes: Optional[int] = None,
        thresholds: Any = 0.5,
        device: str = "auto",
        batch_size: int = 64,
        num_workers: int = 0,
        max_batches: Optional[int] = None,
    ) -> None:
        if task not in _TASKS:
            raise ConfigurationError(f"Unknown evaluation task '{task}'. Valid: {sorted(_TASKS)}.")
        self.model_id = model_id
        self.task = task
        self.labels = list(labels) if labels is not None else None
        self.num_classes = int(num_classes) if num_classes else None
        self.thresholds = thresholds
        self.device = device
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.max_batches = max_batches

    # ------------------------------------------------------------------ #
    def _features(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        return {key: value for key, value in batch.items() if key not in NON_FEATURE_KEYS}

    def _forward(self, model: Any, batch: Mapping[str, Any]) -> Dict[str, Any]:
        features = self._features(batch)
        if self.task == "video":
            mask = batch.get("frames_attention_mask", batch.get("attention_mask"))
            return model(features, timestamps=batch.get("timestamps"), attention_mask=mask)
        return model(features)

    def evaluate(
        self,
        model: Any,
        dataset: Any,
        *,
        collate_fn: Optional[Callable[[Sequence[Dict[str, Any]]], Dict[str, Any]]] = None,
        output_path: Optional[str | Path] = None,
    ) -> Dict[str, Any]:
        torch = _require_torch()
        from torch.utils.data import DataLoader

        device = resolve_device(self.device)
        model.to(device)
        model.eval()
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            collate_fn=collate_fn,
        )

        labels_true: List[int] = []
        labels_pred: List[int] = []
        probs_rows: List["np.ndarray"] = []
        targets_rows: List["np.ndarray"] = []

        with torch.no_grad():
            for batch_index, raw_batch in enumerate(loader):
                if self.max_batches is not None and batch_index >= self.max_batches:
                    break
                batch = {
                    key: (value.to(device) if torch.is_tensor(value) else value)
                    for key, value in raw_batch.items()
                }
                output = self._forward(model, batch)
                logits = output["logits"]
                probabilities = output.get("probabilities")
                if probabilities is None:
                    probabilities = torch.softmax(logits, dim=-1)
                if self.task in {"single_label", "grounding", "video"}:
                    labels = batch.get("label")
                    if labels is None:
                        continue
                    labels_true.extend([int(v) for v in labels.cpu().tolist()])
                    labels_pred.extend([int(v) for v in logits.argmax(dim=-1).cpu().tolist()])
                    probs_rows.append(probabilities.float().cpu().numpy())
                else:  # multi_label
                    target = batch.get("target")
                    if target is None:
                        continue
                    targets_rows.append(target.float().cpu().numpy())
                    probs_rows.append(probabilities.float().cpu().numpy())

        report: Dict[str, Any] = {
            "model_id": self.model_id,
            "task": self.task,
            "device": device,
            "num_samples": len(labels_true) if self.task != "multi_label" else int(sum(r.shape[0] for r in probs_rows)),
        }

        if self.task == "multi_label":
            if probs_rows and targets_rows:
                report["metrics"] = compute_multilabel_metrics(
                    np.concatenate(targets_rows), np.concatenate(probs_rows),
                    thresholds=self.thresholds, labels=self.labels,
                )
        else:
            num_classes = self.num_classes or (
                (max(labels_true + labels_pred) + 1) if (labels_true or labels_pred) else None
            )
            if self.task == "grounding":
                report["metrics"] = compute_grounding_metrics(
                    labels_true, labels_pred, num_classes=num_classes, labels=self.labels
                )
            elif self.task == "video":
                report["metrics"] = compute_video_metrics(
                    labels_true, labels_pred, num_classes=num_classes, labels=self.labels
                )
            else:
                report["metrics"] = compute_classification_metrics(
                    labels_true, labels_pred, num_classes=num_classes, labels=self.labels
                )
            if probs_rows:
                report["calibration"] = compute_calibration_metrics(
                    np.concatenate(probs_rows), labels_true
                )

        if output_path is not None:
            atomic_write_json(Path(output_path), report)
            _logger.info("Wrote benchmark report to %s", output_path)
        return report


__all__ = ["BenchmarkEvaluator", "NON_FEATURE_KEYS"]
