"""Iterable dataset for remote / bounded-cache streaming.

Unlike the indexed datasets, :class:`StreamingFeatureDataset` pulls records from
an iterator (e.g. a bounded remote cache or a generator over shards) and keeps a
``streaming_cursor`` so training can resume from the last consumed record.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Iterator, Optional

from src.data.schema import NOCAPBenchRecord
from src.utils.errors import DependencyError

try:  # torch is optional at import time.
    import torch
    from torch.utils.data import IterableDataset as _TorchIterableDataset
except Exception:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]

    class _TorchIterableDataset:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise DependencyError(
                "PyTorch is required for the streaming dataset.",
                hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
            )


class StreamingFeatureDataset(_TorchIterableDataset):
    """Iterable, resumable dataset over a record stream + feature source."""

    def __init__(
        self,
        records: Iterable[NOCAPBenchRecord] | Callable[[], Iterator[NOCAPBenchRecord]],
        feature_source: Any,
        *,
        transform: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        cursor: int = 0,
        max_samples: Optional[int] = None,
    ) -> None:
        self._source = records
        self.feature_source = feature_source
        self.transform = transform
        self.cursor = int(cursor)
        self.max_samples = max_samples

    # ------------------------------------------------------------------ #
    def _record_iterator(self) -> Iterator[NOCAPBenchRecord]:
        source = self._source() if callable(self._source) else iter(self._source)
        return source

    def _features(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        if self.feature_source is None:
            return {}
        try:
            data = self.feature_source.get_features(record.sample_id)
        except KeyError:
            return {}
        out: Dict[str, Any] = {}
        for group, value in data.items():
            out[group] = torch.as_tensor(value, dtype=torch.float32)
        return out

    def _build(self, record: NOCAPBenchRecord) -> Dict[str, Any]:
        item: Dict[str, Any] = {"sample_id": record.sample_id}
        item.update(self._features(record))
        if self.transform is not None:
            item = self.transform(item)
        return item

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        consumed = 0
        produced = 0
        for record in self._record_iterator():
            consumed += 1
            if consumed <= self.cursor:
                continue
            if self.max_samples is not None and self.max_samples >= 0 and produced >= self.max_samples:
                break
            item = self._build(record)
            self.cursor = consumed
            produced += 1
            yield item

    # ---- serialisation ------------------------------------------------ #
    def state_dict(self) -> Dict[str, int]:
        return {"streaming_cursor": self.cursor}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.cursor = int(state.get("streaming_cursor", 0))


__all__ = ["StreamingFeatureDataset"]
