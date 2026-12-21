"""Evaluation subsystem: metrics and the benchmark evaluator.

Metric modules are pure NumPy and dependency-light; :class:`BenchmarkEvaluator`
runs a trained model over a dataset and dispatches to the right metrics for the
task (single-label, multi-label, grounding or video).
"""

from __future__ import annotations

from src.ml.evaluation.benchmark_evaluator import BenchmarkEvaluator
from src.ml.evaluation.calibration_metrics import (
    brier_score,
    compute_calibration_metrics,
    expected_calibration_error,
    maximum_calibration_error,
    negative_log_likelihood,
    reliability_diagram,
)
from src.ml.evaluation.classification_metrics import (
    compute_classification_metrics,
    confusion_matrix,
    per_class_metrics,
)
from src.ml.evaluation.grounding_metrics import (
    box_accuracy,
    box_iou,
    compute_grounding_metrics,
    dice,
    mean_iou,
)
from src.ml.evaluation.multilabel_metrics import (
    apply_thresholds,
    compute_multilabel_metrics,
    per_category_metrics,
    resolve_thresholds,
)
from src.ml.evaluation.video_metrics import compute_video_metrics, temporal_stability

__all__ = [
    # classification
    "compute_classification_metrics",
    "confusion_matrix",
    "per_class_metrics",
    # multilabel
    "compute_multilabel_metrics",
    "per_category_metrics",
    "apply_thresholds",
    "resolve_thresholds",
    # calibration
    "compute_calibration_metrics",
    "expected_calibration_error",
    "maximum_calibration_error",
    "brier_score",
    "negative_log_likelihood",
    "reliability_diagram",
    # grounding
    "compute_grounding_metrics",
    "box_iou",
    "mean_iou",
    "box_accuracy",
    "dice",
    # video
    "compute_video_metrics",
    "temporal_stability",
    # evaluator
    "BenchmarkEvaluator",
]
