"""Incremental, resumable preprocessing of datasets into NO-CAP-Bench records.

Each dataset is normalised by its adapter into :class:`NOCAPBenchRecord` objects
and written as *shards* under ``processed_data/normalized/<dataset>/``. A small
state file records how far the run has progressed so that an interrupted job can
resume without redoing finished work (a stale/incompatible state is detected via a
fingerprint and reset rather than trusted blindly).

JSONL shards are written atomically (temp file + rename) so a crash mid-shard
never leaves a truncated file. Parquet is produced only on request, at which
point the JSONL shards are consolidated via :func:`src.data.schema.write_bench`.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter
from src.data.schema import NOCAPBenchRecord, read_bench, write_bench
from src.utils.io import atomic_write_json, read_json, stable_hash, write_jsonl
from src.utils.logging_utils import get_logger
from src.utils.paths import get_paths

__all__ = ["Normalizer", "normalize_all"]

_LOGGER = get_logger(__name__)

DEFAULT_SHARD_SIZE = 10_000


class Normalizer:
    """Shard-based, resumable normaliser for a single dataset."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        shard_size: int = DEFAULT_SHARD_SIZE,
        output_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive.")
        self._paths = get_paths(root)
        self._base = Path(output_dir).expanduser() if output_dir else self._paths.normalized
        self._shard_size = shard_size

    # ---- Layout ------------------------------------------------------------
    def dataset_dir(self, dataset: str) -> Path:
        return self._base / dataset

    def state_path(self, dataset: str) -> Path:
        return self._base / f"{dataset}.state.json"

    def shard_paths(self, dataset: str) -> list[Path]:
        directory = self.dataset_dir(dataset)
        if not directory.exists():
            return []
        return sorted(directory.glob("part-*.jsonl"))

    # ---- State -------------------------------------------------------------
    def load_state(self, dataset: str) -> dict[str, Any]:
        path = self.state_path(dataset)
        if not path.exists():
            return {}
        try:
            state = read_json(path)
        except (OSError, ValueError):
            return {}
        return state if isinstance(state, dict) else {}

    def reset(self, dataset: str) -> None:
        """Delete existing shards and state for ``dataset``."""

        for path in self.shard_paths(dataset):
            path.unlink()
        state = self.state_path(dataset)
        if state.exists():
            state.unlink()

    def _fingerprint(self, adapter: DatasetAdapter) -> str:
        return stable_hash(
            {
                "dataset": adapter.name,
                "root": str(adapter.root) if adapter.root else None,
                "shard_size": self._shard_size,
            }
        )

    # ---- Normalisation -----------------------------------------------------
    def normalize(
        self,
        adapter: DatasetAdapter,
        *,
        max_samples: Optional[int] = None,
        resume: bool = True,
    ) -> dict[str, Any]:
        """Normalise ``adapter`` into shards, resuming from prior state by default.

        Returns a small summary dict describing what was written.
        """

        dataset = adapter.name
        fingerprint = self._fingerprint(adapter)
        self.dataset_dir(dataset).mkdir(parents=True, exist_ok=True)

        state = self.load_state(dataset) if resume else {}
        if state.get("fingerprint") != fingerprint:
            if state:
                _LOGGER.info("State fingerprint changed for %s; resetting.", dataset)
            self.reset(dataset)
            state = {}

        already_written = int(state.get("written", 0))
        next_index = int(state.get("next_index", 0))
        shard_index = next_index
        written_total = already_written
        new_count = 0

        buffer: list[dict[str, Any]] = []

        def flush() -> None:
            nonlocal buffer, shard_index, written_total
            if not buffer:
                return
            target = self.dataset_dir(dataset) / f"part-{shard_index:05d}.jsonl"
            write_jsonl(target, buffer)
            written_total += len(buffer)
            shard_index += 1
            buffer = []
            self._save_state(dataset, fingerprint, written_total, shard_index, completed=False)

        try:
            for index, record in enumerate(adapter.normalize()):
                if index < already_written:
                    continue
                buffer.append(record.to_dict())
                new_count += 1
                if len(buffer) >= self._shard_size:
                    flush()
                if max_samples is not None and new_count >= max_samples:
                    break
        finally:
            flush()

        self._save_state(dataset, fingerprint, written_total, shard_index, completed=True)
        summary = {
            "dataset": dataset,
            "new_records": new_count,
            "total_records": written_total,
            "shards": shard_index,
            "output_dir": str(self.dataset_dir(dataset)),
        }
        _LOGGER.info("Normalised %s: %s", dataset, summary)
        return summary

    def _save_state(
        self,
        dataset: str,
        fingerprint: str,
        written: int,
        next_index: int,
        *,
        completed: bool,
    ) -> None:
        atomic_write_json(
            self.state_path(dataset),
            {
                "dataset": dataset,
                "fingerprint": fingerprint,
                "written": written,
                "next_index": next_index,
                "completed": completed,
            },
        )

    # ---- Reading / consolidation ------------------------------------------
    def iter_normalized(self, dataset: str) -> Iterator[NOCAPBenchRecord]:
        """Iterate the records stored in a dataset's JSONL shards."""

        for shard in self.shard_paths(dataset):
            yield from read_bench(shard)

    def to_jsonl(self, dataset: str, *, output: str | os.PathLike[str] | None = None) -> Path:
        """Consolidate shards into a single JSONL file."""

        target = Path(output) if output else self._base / f"{dataset}.jsonl"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bench(self.iter_normalized(dataset), target)
        return target

    def to_parquet(self, dataset: str, *, output: str | os.PathLike[str] | None = None) -> Path:
        """Consolidate shards into a single Parquet file (requires pyarrow/fastparquet)."""

        target = Path(output) if output else self._base / f"{dataset}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        write_bench(self.iter_normalized(dataset), target)
        return target


def normalize_all(
    root: str | os.PathLike[str] | None = None,
    *,
    datasets: Optional[list[str]] = None,
    max_samples: Optional[int] = None,
    resume: bool = True,
    shard_size: int = DEFAULT_SHARD_SIZE,
    output_dir: str | os.PathLike[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Normalise several datasets using the discovery-provided adapters.

    Returns a mapping of dataset id to its :meth:`Normalizer.normalize` summary.
    """

    from src.data.discovery import DATASET_IDS, Discovery

    discovery = Discovery(root, sample_size=0)
    adapters = discovery.adapters()
    selected = datasets or list(DATASET_IDS)
    normalizer = Normalizer(root, shard_size=shard_size, output_dir=output_dir)

    summaries: dict[str, dict[str, Any]] = {}
    for dataset_id in selected:
        adapter = adapters.get(dataset_id)
        if adapter is None:
            _LOGGER.warning("Skipping unknown dataset id: %s", dataset_id)
            continue
        summaries[dataset_id] = normalizer.normalize(
            adapter, max_samples=max_samples, resume=resume
        )
    return summaries
