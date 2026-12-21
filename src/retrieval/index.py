"""Vector index abstraction with FAISS and dependency-free numpy backends."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from src.utils.errors import DependencyError, ValidationError
from src.utils.io import atomic_write_text, read_json
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

FilterValue = Any
MetadataFilter = Dict[str, FilterValue]


def _normalize(vector: Sequence[float]) -> List[float]:
    norm = sum(float(v) * float(v) for v in vector) ** 0.5
    if norm == 0.0:
        return [float(v) for v in vector]
    return [float(v) / norm for v in vector]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return float(sum(float(x) * float(y) for x, y in zip(a, b)))


def _matches(metadata: Dict[str, Any], filters: Optional[MetadataFilter]) -> bool:
    if not filters:
        return True
    for key, expected in filters.items():
        actual = metadata.get(key)
        if callable(expected):
            if not expected(actual):  # type: ignore[misc]
                return False
        elif actual != expected:
            return False
    return True


class NumpyIndex:
    """Pure-Python / numpy cosine index. Deterministic and always available."""

    backend = "numpy"

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValidationError("Index dimension must be positive.")
        self.dim = dim
        self._ids: List[str] = []
        self._vectors: List[List[float]] = []
        self._metadata: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> List[str]:
        return list(self._ids)

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        if len(ids) != len(vectors):
            raise ValidationError("ids and vectors must have equal length.")
        for i, identity in enumerate(ids):
            vector = list(map(float, vectors[i]))
            if len(vector) != self.dim:
                raise ValidationError(f"Vector dim {len(vector)} != index dim {self.dim}.")
            meta = dict(metadatas[i]) if metadatas is not None else {}
            self._ids.append(str(identity))
            self._vectors.append(_normalize(vector))
            self._metadata.append(meta)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 8,
        filters: Optional[MetadataFilter] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        if len(query_vector) != self.dim:
            raise ValidationError(f"Query dim {len(query_vector)} != index dim {self.dim}.")
        query = _normalize(query_vector)
        scored: List[Tuple[str, float, Dict[str, Any]]] = []
        for identity, vector, meta in zip(self._ids, self._vectors, self._metadata):
            if not _matches(meta, filters):
                continue
            scored.append((identity, _dot(query, vector), meta))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(0, top_k)]

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        payload = {
            "backend": self.backend,
            "dim": self.dim,
            "ids": self._ids,
            "vectors": self._vectors,
            "metadata": self._metadata,
        }
        return atomic_write_text(target, json.dumps(payload, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "NumpyIndex":
        data = read_json(path)
        index = cls(int(data["dim"]))
        index._ids = list(data.get("ids", []))
        index._vectors = [list(map(float, v)) for v in data.get("vectors", [])]
        index._metadata = [dict(m) for m in data.get("metadata", [])]
        return index


class FaissIndex:
    """FAISS inner-product index, imported lazily on construction."""

    backend = "faiss"

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValidationError("Index dimension must be positive.")
        try:
            import faiss  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise DependencyError(
                "faiss is required for the faiss retrieval backend.",
                hint="Install with `pip install faiss-cpu` or set retrieval.backend=numpy.",
            ) from exc
        self._faiss = faiss
        self.dim = dim
        self._index = faiss.IndexFlatIP(dim)
        self._ids: List[str] = []
        self._metadata: List[Dict[str, Any]] = []

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def ids(self) -> List[str]:
        return list(self._ids)

    def add(
        self,
        ids: Sequence[str],
        vectors: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        import numpy as np  # type: ignore

        if len(ids) != len(vectors):
            raise ValidationError("ids and vectors must have equal length.")
        matrix = np.asarray([_normalize(list(map(float, v))) for v in vectors], dtype="float32")
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValidationError(f"Vectors must be shaped (N, {self.dim}).")
        self._index.add(matrix)
        for i, identity in enumerate(ids):
            self._ids.append(str(identity))
            self._metadata.append(dict(metadatas[i]) if metadatas is not None else {})

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 8,
        filters: Optional[MetadataFilter] = None,
    ) -> List[Tuple[str, float, Dict[str, Any]]]:
        import numpy as np  # type: ignore

        if len(query_vector) != self.dim:
            raise ValidationError(f"Query dim {len(query_vector)} != index dim {self.dim}.")
        scan = len(self._ids) if filters else max(1, top_k)
        query = np.asarray([_normalize(list(map(float, query_vector)))], dtype="float32")
        scores, indices = self._index.search(query, min(scan, len(self._ids)) or 1)
        results: List[Tuple[str, float, Dict[str, Any]]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._ids):
                continue
            meta = self._metadata[idx]
            if not _matches(meta, filters):
                continue
            results.append((self._ids[idx], float(score), meta))
            if len(results) >= top_k:
                break
        return results

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(target))
        meta_path = target.with_suffix(target.suffix + ".meta.json")
        atomic_write_text(
            meta_path,
            json.dumps({"ids": self._ids, "metadata": self._metadata, "dim": self.dim}, ensure_ascii=False),
        )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "FaissIndex":
        target = Path(path)
        data = read_json(target.with_suffix(target.suffix + ".meta.json"))
        index = cls(int(data["dim"]))
        index._index = index._faiss.read_index(str(target))
        index._ids = list(data.get("ids", []))
        index._metadata = [dict(m) for m in data.get("metadata", [])]
        return index


def create_index(backend: str, dim: int) -> Any:
    """Create a vector index. Falls back to numpy when faiss is unavailable loosely."""

    backend = (backend or "numpy").lower()
    if backend == "faiss":
        return FaissIndex(dim)
    if backend in {"numpy", "np", "fallback", "memory"}:
        return NumpyIndex(dim)
    raise DependencyError(
        f"Unknown vector index backend '{backend}'.",
        hint="Supported backends: faiss, numpy.",
    )


__all__ = ["NumpyIndex", "FaissIndex", "create_index", "MetadataFilter", "FilterValue", "Callable"]
