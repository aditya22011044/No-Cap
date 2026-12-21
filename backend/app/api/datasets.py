"""Dataset inventory, audit and remote-status endpoints."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter

from backend.app.api.deps import ServicesDep
from backend.app.schemas.datasets import (
    DatasetStatus,
    DatasetsResponse,
    RemoteDatasetStatus,
    RemoteStatusResponse,
)
from src.data.discovery import DATASET_IDS, Discovery
from src.utils.config import load_config
from src.utils.io import read_json
from src.utils.logging_utils import get_logger

router = APIRouter(tags=["datasets"])

_logger = get_logger(__name__)

_REMOTE_IDS = ("coco2017", "vqa_v2", "gqa")


def _dataset_config() -> Any:
    try:
        return load_config("datasets")
    except Exception as exc:  # noqa: BLE001 - configuration is best-effort for display
        _logger.warning("Could not load dataset config: %s", exc)
        return None


def _cfg_for(config: Any, dataset_id: str) -> Dict[str, Any]:
    if config is None:
        return {}
    value = config.get(f"datasets.{dataset_id}", {})
    return value if isinstance(value, dict) else {}


def _status(dataset_id: str, data: Dict[str, Any], config: Any) -> DatasetStatus:
    cfg = _cfg_for(config, dataset_id)
    available = bool(data.get("available"))
    validated = bool(data.get("validated"))
    notes = data.get("notes") or []
    return DatasetStatus(
        name=dataset_id,
        access=cfg.get("access"),
        source=cfg.get("source", "local"),
        role=cfg.get("role"),
        version=cfg.get("version"),
        available=available,
        audit_status="validated" if validated else ("discovered" if available else "missing"),
        media_count=data.get("media_files"),
        annotation_count=data.get("annotation_files"),
        validated_sample_count=data.get("sampled_validated"),
        missing_files=data.get("missing_media"),
        corrupted_files=data.get("corrupted"),
        tasks=cfg.get("tasks"),
        notes=" | ".join(str(note) for note in notes) if notes else None,
    )


def _inventory_from_disk(container: ServicesDep) -> Optional[Dict[str, Any]]:
    path: Path = container.settings.paths.dataset_audit / "dataset_inventory.json"
    if not path.exists():
        return None
    try:
        data = read_json(path)
    except Exception as exc:  # noqa: BLE001 - a stale audit file must not break the endpoint
        _logger.warning("Could not read dataset inventory %s: %s", path, exc)
        return None
    return data if isinstance(data, dict) else None


@router.get("/datasets", response_model=DatasetsResponse)
def list_datasets(container: ServicesDep) -> DatasetsResponse:
    """Discover every dataset under the configured data root."""

    config = _dataset_config()
    discovery = Discovery(sample_size=0)
    results = discovery.discover_all()
    return DatasetsResponse(
        datasets=[_status(dataset_id, results[dataset_id].to_dict(), config) for dataset_id in DATASET_IDS]
    )


@router.get("/datasets/audit", response_model=DatasetsResponse)
def dataset_audit(container: ServicesDep) -> DatasetsResponse:
    """Return the most recent dataset audit (falls back to live discovery)."""

    config = _dataset_config()
    inventory = _inventory_from_disk(container)
    if inventory is None:
        return list_datasets(container)
    return DatasetsResponse(
        datasets=[
            _status(dataset_id, inventory.get(dataset_id, {}) or {}, config)
            for dataset_id in DATASET_IDS
        ]
    )


@router.get("/datasets/remote-status", response_model=RemoteStatusResponse)
def remote_status(container: ServicesDep) -> RemoteStatusResponse:
    """Best-effort reachability probe for the remotely-accessed datasets."""

    config = _dataset_config()
    records: List[RemoteDatasetStatus] = []
    for dataset_id in _REMOTE_IDS:
        cfg = _cfg_for(config, dataset_id)
        source_id = cfg.get("dataset_id")
        if not source_id:
            records.append(RemoteDatasetStatus(dataset=dataset_id, reachable=None, message="No remote source configured."))
            continue
        started = time.perf_counter()
        try:
            from src.data.remote.connectivity import ConnectivityChecker

            check = ConnectivityChecker(timeout=8.0).dataset_access(str(source_id))
            latency = round((time.perf_counter() - started) * 1000.0, 1)
            records.append(
                RemoteDatasetStatus(
                    dataset=dataset_id,
                    reachable=bool(check.get("ok")),
                    latency_ms=latency,
                    message=check.get("error") or ("reachable" if check.get("ok") else "unreachable"),
                    checked_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                )
            )
        except Exception as exc:  # noqa: BLE001 - connectivity is inherently best-effort
            records.append(
                RemoteDatasetStatus(
                    dataset=dataset_id,
                    reachable=False,
                    message=str(exc),
                    checked_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
                )
            )
    return RemoteStatusResponse(datasets=records)


__all__ = ["router"]
