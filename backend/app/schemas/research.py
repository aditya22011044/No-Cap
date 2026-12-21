"""Research artefact schemas (metrics, benchmarks, ablation, calibration).

Every payload carries an ``available`` flag. When the corresponding artefact is
absent the endpoint returns ``{"available": false, ...}`` with empty collections
rather than inventing numbers.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import ConfigDict, Field

from backend.app.schemas.common import BaseSchema


class ModelComparisonRow(BaseSchema):
    model_config = ConfigDict(extra="allow")

    model: str
    metrics: Dict[str, Any] = Field(default_factory=dict)


class ConfusionMatrixData(BaseSchema):
    labels: List[str] = Field(default_factory=list)
    matrix: List[List[int]] = Field(default_factory=list)


class PerClassMetric(BaseSchema):
    label: str
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    support: Optional[int] = None


class MultiLabelMetrics(BaseSchema):
    labels: List[str] = Field(default_factory=list)
    per_label_f1: List[float] = Field(default_factory=list)
    macro_f1: Optional[float] = None
    micro_f1: Optional[float] = None
    samples: Optional[int] = None


class LossCurvePoint(BaseSchema):
    epoch: int
    train_loss: Optional[float] = None
    val_loss: Optional[float] = None


class DistributionPoint(BaseSchema):
    category: str
    count: int


class ErrorAnalysisItem(BaseSchema):
    analysis_id: Optional[str] = None
    category: str
    detail: str
    count: Optional[int] = None


class LatencyPoint(BaseSchema):
    model: str
    p50_ms: Optional[float] = None
    p90_ms: Optional[float] = None
    p99_ms: Optional[float] = None
    mean_ms: Optional[float] = None


class GpuMemoryPoint(BaseSchema):
    model: str
    peak_mb: Optional[float] = None
    reserved_mb: Optional[float] = None


class ResearchMetrics(BaseSchema):
    available: bool = False
    generated_at: Optional[str] = None
    model_comparison: Optional[List[ModelComparisonRow]] = None
    confusion_matrices: Optional[Dict[str, ConfusionMatrixData]] = None
    per_class_f1: Optional[Dict[str, List[PerClassMetric]]] = None
    multi_label_metrics: Optional[Dict[str, MultiLabelMetrics]] = None
    loss_curves: Optional[Dict[str, List[LossCurvePoint]]] = None
    grounding_metrics: Optional[Dict[str, float]] = None
    dataset_distributions: Optional[Dict[str, List[DistributionPoint]]] = None
    error_analysis: Optional[List[ErrorAnalysisItem]] = None
    latency: Optional[List[LatencyPoint]] = None
    gpu_memory: Optional[List[GpuMemoryPoint]] = None
    experiment_configs: Optional[List[Dict[str, Any]]] = None


class BenchmarkResult(BaseSchema):
    dataset: str
    protocol: Optional[str] = None
    metric: Optional[str] = None
    baseline: Optional[float] = None
    nocap: Optional[float] = None
    available: bool = False
    splits: Optional[Dict[str, float]] = None
    notes: Optional[str] = None


class BenchmarksData(BaseSchema):
    available: bool = False
    benchmarks: List[BenchmarkResult] = Field(default_factory=list)


class AblationRow(BaseSchema):
    name: str
    metrics: Dict[str, float] = Field(default_factory=dict)
    notes: Optional[str] = None


class AblationData(BaseSchema):
    available: bool = False
    baseline: Optional[str] = None
    rows: List[AblationRow] = Field(default_factory=list)


class CalibrationPoint(BaseSchema):
    bin: int
    confidence: float
    accuracy: float
    count: Optional[int] = None


class RiskCoveragePoint(BaseSchema):
    coverage: float
    risk: float


class CalibrationData(BaseSchema):
    available: bool = False
    reliability: Optional[Dict[str, List[CalibrationPoint]]] = None
    risk_coverage: Optional[Dict[str, List[RiskCoveragePoint]]] = None
    ece: Optional[Dict[str, float]] = None
    brier: Optional[Dict[str, float]] = None
    method: Optional[str] = None
    notes: Optional[str] = None


__all__ = [
    "ModelComparisonRow",
    "ConfusionMatrixData",
    "PerClassMetric",
    "MultiLabelMetrics",
    "LossCurvePoint",
    "DistributionPoint",
    "ErrorAnalysisItem",
    "LatencyPoint",
    "GpuMemoryPoint",
    "ResearchMetrics",
    "BenchmarkResult",
    "BenchmarksData",
    "AblationRow",
    "AblationData",
    "CalibrationPoint",
    "RiskCoveragePoint",
    "CalibrationData",
]
