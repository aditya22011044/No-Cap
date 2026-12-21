"""Calibration subsystem: temperature scaling, thresholds and selective prediction.

All calibration is fitted on the dedicated **calibration** split; fitting on the
test split is rejected (see :func:`ensure_calibration_split`). The fitted
parameters are serialised into ``calibration.json`` inside each model artifact.
"""

from __future__ import annotations

from src.ml.calibration.selective_prediction import (
    SelectivePredictor,
    risk_coverage_curve,
    risk_coverage_summary,
    selective_risk,
)
from src.ml.calibration.temperature_scaling import (
    CALIBRATION_SPLIT,
    TemperatureScaler,
    ensure_calibration_split,
    fit_temperature,
)
from src.ml.calibration.threshold_selection import (
    apply_thresholds,
    default_grid,
    select_thresholds,
    threshold_report,
)

__all__ = [
    "TemperatureScaler",
    "fit_temperature",
    "ensure_calibration_split",
    "CALIBRATION_SPLIT",
    "select_thresholds",
    "apply_thresholds",
    "threshold_report",
    "default_grid",
    "SelectivePredictor",
    "risk_coverage_curve",
    "risk_coverage_summary",
    "selective_risk",
]
