"""Build the unified NO-CAP-Bench from every adapter.

``build_nocap_bench`` streams records from the discovery-provided adapters and
writes a single combined bench as JSONL and Parquet through
:func:`src.data.schema.write_bench`. Only metadata and media *references* are
stored - raw images/videos are never embedded.

Fields remain nullable: datasets that lack an attribute leave it ``None`` rather
than inventing a value. The Parquet file is derived from the JSONL file (read
back and re-serialised) so the expensive normalisation pass runs only once.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.discovery import DATASET_IDS, Discovery
from src.data.schema import NOCAPBenchRecord, read_bench, write_bench
from src.utils.io import atomic_write_json, stable_hash
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

__all__ = ["build_nocap_bench", "iter_unified_records"]

_LOGGER = get_logger(__name__)

#: Datasets whose role is an external benchmark (never used for training).
EXTERNAL_BENCHMARKS = {"hallusegbench", "hallusionbench"}


def iter_unified_records(
    root: str | os.PathLike[str] | None = None,
    *,
    datasets: Optional[list[str]] = None,
    max_samples: Optional[int] = None,
    include_external: bool = True,
) -> Iterator[NOCAPBenchRecord]:
    """Yield records from the selected adapters, in a stable dataset order."""

    discovery = Discovery(root, sample_size=0)
    adapters = discovery.adapters()
    selected = datasets or list(DATASET_IDS)
    for dataset_id in selected:
        adapter = adapters.get(dataset_id)
        if adapter is None:
            _LOGGER.warning("Skipping unknown dataset id: %s", dataset_id)
            continue
        if not include_external and dataset_id in EXTERNAL_BENCHMARKS:
            continue
        yield from adapter.safe_normalize(max_samples=max_samples)


def build_nocap_bench(
    root: str | os.PathLike[str] | None = None,
    *,
    output_dir: str | os.PathLike[str] | None = None,
    datasets: Optional[list[str]] = None,
    max_samples: Optional[int] = None,
    include_external: bool = True,
    formats: tuple[str, ...] = ("jsonl", "parquet"),
) -> dict[str, Any]:
    """Build the unified bench and return a summary of the written artifacts.

    Parameters
    ----------
    root:
        Override for the data root (folder containing the datasets).
    output_dir:
        Override for the output directory (defaults to ``processed_data/nocap_bench``).
    datasets:
        Subset of dataset ids to include (defaults to all eight).
    max_samples:
        Optional per-dataset cap (useful for smoke tests).
    include_external:
        Whether to include the external benchmarks.
    formats:
        Any of ``("jsonl", "parquet")``.
    """

    out = Path(output_dir).expanduser() if output_dir else get_paths(root).nocap_bench
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = out / "nocap_bench.jsonl"
    parquet_path = out / "nocap_bench.parquet"

    counts: dict[str, int] = {}

    def counting_iter() -> Iterator[NOCAPBenchRecord]:
        for record in iter_unified_records(
            root, datasets=datasets, max_samples=max_samples, include_external=include_external
        ):
            counts[record.source_dataset] = counts.get(record.source_dataset, 0) + 1
            yield record

    written: dict[str, str] = {}
    if "jsonl" in formats:
        write_bench(counting_iter(), jsonl_path)
        written["jsonl"] = str(jsonl_path)
    if "parquet" in formats:
        if "jsonl" in formats:
            write_bench(read_bench(jsonl_path), parquet_path)
        else:
            write_bench(counting_iter(), parquet_path)
        written["parquet"] = str(parquet_path)

    total = sum(counts.values())
    meta = {
        "total_records": total,
        "per_dataset": counts,
        "datasets": datasets or list(DATASET_IDS),
        "include_external": include_external,
        "fingerprint": stable_hash({"counts": counts, "datasets": datasets or list(DATASET_IDS)}),
        "artifacts": written,
    }
    atomic_write_json(out / "nocap_bench_meta.json", meta)
    _LOGGER.info("Built NO-CAP-Bench: %s records -> %s", total, out)

    summary: dict[str, Any] = {"total_records": total, "per_dataset": counts}
    summary.update(written)
    return summary
