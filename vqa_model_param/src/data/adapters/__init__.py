"""Dataset adapters translating raw datasets into NO-CAP-Bench records."""

from __future__ import annotations

from src.data.adapters.base import (
    DatasetAdapter,
    DiscoveryResult,
    count_by_extension,
    iter_paths,
    resolve_local_root,
)
from src.data.adapters.coco_adapter import CocoAdapter
from src.data.adapters.gqa_adapter import GqaAdapter
from src.data.adapters.hallusionbench_adapter import HallusionBenchAdapter
from src.data.adapters.hallusegbench_adapter import HalluSegBenchAdapter
from src.data.adapters.msrvtt_adapter import MSRVTTAdapter
from src.data.adapters.msvd_qa_adapter import MSVDQAAdapter
from src.data.adapters.visual_genome_adapter import VisualGenomeAdapter
from src.data.adapters.vqa_adapter import VqaAdapter

__all__ = [
    "DatasetAdapter",
    "DiscoveryResult",
    "iter_paths",
    "count_by_extension",
    "resolve_local_root",
    "CocoAdapter",
    "VqaAdapter",
    "GqaAdapter",
    "VisualGenomeAdapter",
    "MSRVTTAdapter",
    "MSVDQAAdapter",
    "HalluSegBenchAdapter",
    "HallusionBenchAdapter",
]
