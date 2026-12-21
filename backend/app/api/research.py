"""Research artefact endpoints (metrics, benchmarks, ablation, calibration).

Every endpoint reads the artefacts produced by the evaluation/research notebooks
under ``artifacts/`` and returns ``{"available": false}`` when they are absent.
No research number is ever invented; a value is shown only if it was written to
disk by an actual experiment.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.schemas.research import (
    AblationData,
    AblationRow,
    BenchmarkResult,
    BenchmarksData,
    CalibrationData,
    ResearchMetrics,
)
from src.utils.io import read_json
from src.utils.logging_utils import get_logger

router = APIRouter(tags=["research"])

_logger = get_logger(__name__)


def _read(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    try:
        return read_json(path)
    except Exception as exc:  # noqa: BLE001 - a corrupt artefact must not crash the API
        _logger.warning("Could not read research artefact %s: %s", path, exc)
        return None


def _first(paths: List[Path]) -> Optional[Any]:
    for path in paths:
        data = _read(path)
        if data is not None:
            return data
    return None


@router.get("/research/metrics", response_model=ResearchMetrics)
def research_metrics(container: ServicesDep) -> ResearchMetrics:
    """Return aggregated evaluation metrics (or ``available: false``)."""

    research = container.settings.paths.research
    data = _first([research / "metrics.json", research / "research_metrics.json"])
    if not isinstance(data, dict):
        return ResearchMetrics(available=False)
    payload = dict(data)
    payload.setdefault("available", True)
    return ResearchMetrics(**payload)


@router.get("/research/benchmarks", response_model=BenchmarksData)
def research_benchmarks(container: ServicesDep) -> BenchmarksData:
    """Return benchmark results (or ``available: false``)."""

    paths = container.settings.paths
    data = _first([paths.benchmarks / "benchmarks.json", paths.research / "benchmarks.json"])
    if data is None:
        return BenchmarksData(available=False)
    if isinstance(data, list):
        return BenchmarksData(available=bool(data), benchmarks=[BenchmarkResult(**row) for row in data])
    rows: List[Dict[str, Any]] = data.get("benchmarks") or []
    return BenchmarksData(
        available=bool(data.get("available", bool(rows))),
        benchmarks=[BenchmarkResult(**row) for row in rows],
    )


@router.get("/research/ablation", response_model=AblationData)
def research_ablation(container: ServicesDep) -> AblationData:
    """Return ablation rows (or ``available: false``)."""

    research = container.settings.paths.research
    data = _first([research / "ablation.json", research / "ablations.json"])
    if not isinstance(data, dict):
        return AblationData(available=False)
    rows: List[Dict[str, Any]] = data.get("rows") or []
    return AblationData(
        available=bool(data.get("available", bool(rows))),
        baseline=data.get("baseline"),
        rows=[AblationRow(**row) for row in rows],
    )


@router.get("/research/calibration", response_model=CalibrationData)
def research_calibration(container: ServicesDep) -> CalibrationData:
    """Return calibration diagnostics (or ``available: false``)."""

    research = container.settings.paths.research
    data = _first([research / "calibration.json", research / "calibration_metrics.json"])
    if not isinstance(data, dict):
        return CalibrationData(available=False)
    payload = dict(data)
    payload.setdefault("available", True)
    return CalibrationData(**payload)


__all__ = ["router"]
