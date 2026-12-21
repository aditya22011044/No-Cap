"""Dataset discovery across all eight NO-CAP AI datasets.

Discovery tolerates *alternative* folder names (from ``local_hints`` in
``configs/datasets.yaml``) and keeps count provenance strictly separated:

* ``catalog_reported``   - what a remote catalog advertises (best-effort, opt-in).
* ``locally_discovered`` - folders/files actually found under the data root.
* ``validated_count``    - items whose annotations parsed successfully.
* ``sampled_validated``  - items successfully normalised from a small sample.
* ``unknown_count``      - media present but not verifiable without an id list.

Counts are never collapsed into a single number, because the differences are the
whole point of the inventory (a catalog can advertise 1.2M items while the local
copy holds only a handful).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, resolve_local_root
from src.data.adapters.coco_adapter import CocoAdapter
from src.data.adapters.gqa_adapter import GqaAdapter
from src.data.adapters.hallusionbench_adapter import HallusionBenchAdapter
from src.data.adapters.hallusegbench_adapter import HalluSegBenchAdapter
from src.data.adapters.msrvtt_adapter import MSRVTTAdapter
from src.data.adapters.msvd_qa_adapter import MSVDQAAdapter
from src.data.adapters.visual_genome_adapter import VisualGenomeAdapter
from src.data.adapters.vqa_adapter import VqaAdapter
from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

__all__ = ["Discovery", "discover_all", "resolve_data_root"]

_LOGGER = get_logger(__name__)

#: Dataset ids in a stable order, matching ``configs/datasets.yaml``.
DATASET_IDS: tuple[str, ...] = (
    "coco2017",
    "vqa_v2",
    "gqa",
    "msrvtt",
    "msvd_qa",
    "visual_genome",
    "hallusegbench",
    "hallusionbench",
)

_REMOTE_DATASETS = {"coco2017", "vqa_v2", "gqa"}


def resolve_data_root(root: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the data root from an explicit value or ``configs/datasets.yaml``."""

    if root is not None:
        return Path(root).expanduser().resolve()
    config = load_config("datasets")
    configured = str(config.get("data_root", "./Data"))
    candidate = Path(configured)
    if not candidate.is_absolute():
        candidate = get_paths().root / candidate
    return candidate.expanduser().resolve()


class Discovery:
    """Discover the availability of every dataset under a data root."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        include_catalog: bool = False,
        sample_size: int = 20,
    ) -> None:
        self.data_root = resolve_data_root(root)
        self._config = load_config("datasets")
        self._include_catalog = include_catalog
        self._sample_size = sample_size
        self._adapters: Optional[dict[str, DatasetAdapter]] = None

    # ---- Adapter construction ---------------------------------------------
    def _dataset_cfg(self, dataset_id: str) -> dict[str, Any]:
        value = self._config.get(f"datasets.{dataset_id}", {})
        return value if isinstance(value, dict) else {}

    def _local_root(self, dataset_id: str) -> Optional[Path]:
        cfg = self._dataset_cfg(dataset_id)
        default = str(cfg.get("path") or dataset_id)
        hints = cfg.get("local_hints") or []
        return resolve_local_root(self.data_root, default=default, hints=hints)

    def _build_adapters(self) -> dict[str, DatasetAdapter]:
        if self._adapters is not None:
            return self._adapters

        roots = {dataset_id: self._local_root(dataset_id) for dataset_id in DATASET_IDS}
        adapters: dict[str, DatasetAdapter] = {
            "coco2017": CocoAdapter(roots["coco2017"]),
            "vqa_v2": VqaAdapter(roots["vqa_v2"], media_provider_root=roots["coco2017"]),
            "gqa": GqaAdapter(roots["gqa"], media_provider_root=roots["visual_genome"]),
            "msrvtt": MSRVTTAdapter(roots["msrvtt"]),
            "msvd_qa": MSVDQAAdapter(roots["msvd_qa"]),
            "visual_genome": VisualGenomeAdapter(roots["visual_genome"]),
            "hallusegbench": HalluSegBenchAdapter(roots["hallusegbench"]),
            "hallusionbench": HallusionBenchAdapter(roots["hallusionbench"]),
        }
        self._adapters = adapters
        return adapters

    def adapters(self) -> dict[str, DatasetAdapter]:
        """Return the mapping of dataset id to its adapter instance."""

        return dict(self._build_adapters())

    # ---- Catalog provenance -----------------------------------------------
    def _catalog_reported(self, dataset_id: str) -> Optional[int]:
        if not self._include_catalog or dataset_id not in _REMOTE_DATASETS:
            return None
        dataset_source_id = self._dataset_cfg(dataset_id).get("dataset_id")
        if not dataset_source_id:
            return None
        try:
            from src.data.remote.kaggle_catalog import KaggleCatalog

            files = KaggleCatalog().dataset_files(str(dataset_source_id))
            return len(files)
        except Exception as exc:  # noqa: BLE001 - catalog lookup is best-effort
            _LOGGER.warning("Catalog lookup failed for %s: %s", dataset_id, exc)
            return None

    # ---- Sampling ----------------------------------------------------------
    def _sampled_validated(self, adapter: DatasetAdapter) -> Optional[int]:
        if self._sample_size <= 0:
            return None
        produced = 0
        try:
            for _record in adapter.safe_normalize(max_samples=self._sample_size):
                produced += 1
        except Exception as exc:  # noqa: BLE001 - sampling must never crash discovery
            _LOGGER.warning("Sampling failed for %s: %s", adapter.name, exc)
            return None
        return produced

    # ---- Public API --------------------------------------------------------
    def discover_one(self, dataset_id: str) -> DiscoveryResult:
        """Discover a single dataset by id."""

        adapter = self._build_adapters().get(dataset_id)
        if adapter is None:
            raise KeyError(f"Unknown dataset id: {dataset_id!r}. Known: {DATASET_IDS}")
        return self._enrich(adapter, dataset_id)

    def discover_all(self) -> dict[str, DiscoveryResult]:
        """Discover every dataset, returning a stable-ordered mapping."""

        return {dataset_id: self._enrich(adapter, dataset_id) for dataset_id, adapter in self._build_adapters().items()}

    def _enrich(self, adapter: DatasetAdapter, dataset_id: str) -> DiscoveryResult:
        result = adapter.discover()
        result.catalog_reported = self._catalog_reported(dataset_id)
        if result.validated and result.validated_count is None:
            result.validated_count = result.locally_discovered
        result.sampled_validated = self._sampled_validated(adapter)
        if result.unknown_count is None:
            result.unknown_count = result.media_files
        return result


def discover_all(
    root: str | os.PathLike[str] | None = None,
    *,
    include_catalog: bool = False,
    sample_size: int = 20,
) -> dict[str, DiscoveryResult]:
    """Discover every dataset under ``root`` (or the configured data root)."""

    return Discovery(root, include_catalog=include_catalog, sample_size=sample_size).discover_all()
