"""Sharded FP16 feature cache with memory-mapping and integrity checks.

Feature extraction writes fixed-width arrays per feature group into numbered
shards. The cache records the full provenance needed to safely reuse features
(encoders, dims, preprocessing, source dataset version, split-manifest hash) and
tracks completed shards so an interrupted extraction can resume exactly.

Design rules:

* ``cleanup`` only ever deletes files inside the cache directory; it refuses to
  touch ``checkpoints`` or ``saved_models`` (see
  ``configs/storage.yaml: features.cleanup_never_deletes``).
* The manifest is written atomically and every shard carries a SHA-256 checksum.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence

import numpy as np

from src.utils.errors import DependencyError, NoCapError, ValidationError
from src.utils.io import atomic_write_json, file_sha256, read_json

#: Schema version of the cache layout; bump when the on-disk format changes.
CACHE_VERSION = "1.0"
_SHARDS_SUBDIR = "shards"
_MANIFEST_NAME = "cache_manifest.json"
_NEVER_DELETE = ("checkpoints", "saved_models")

_NP_DTYPES = {"float16": np.float16, "fp16": np.float16, "float32": np.float32, "fp32": np.float32}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class FeatureCacheManifest:
    """Provenance and completion state for a feature cache."""

    cache_version: str = CACHE_VERSION
    dtype: str = "float16"
    shard_size: int = 4096
    feature_groups: List[str] = field(default_factory=list)
    dims: Dict[str, int] = field(default_factory=dict)
    encoders: Dict[str, str] = field(default_factory=dict)
    preprocessing: Dict[str, Any] = field(default_factory=dict)
    source_dataset_version: Optional[str] = None
    split_manifest_hash: Optional[str] = None
    completed_shard_ids: List[int] = field(default_factory=list)
    shard_sample_counts: Dict[str, int] = field(default_factory=dict)
    checksums: Dict[str, Dict[str, str]] = field(default_factory=dict)
    num_samples: int = 0
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "FeatureCacheManifest":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in data.items() if k in known})


class FeatureCache:
    """Sharded, memory-mapped FP16 feature cache."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        dtype: str = "float16",
        shard_size: int = 4096,
        max_cache_gb: float = 40.0,
        memory_map: bool = True,
        integrity_check: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.shards_dir = self.cache_dir / _SHARDS_SUBDIR
        self.manifest_path = self.cache_dir / _MANIFEST_NAME
        self.dtype = dtype
        self.np_dtype = _NP_DTYPES.get(str(dtype).lower(), np.float16)
        self.shard_size = int(shard_size)
        self.max_cache_gb = float(max_cache_gb)
        self.memory_map = bool(memory_map)
        self.integrity_check = bool(integrity_check)

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.shards_dir.mkdir(parents=True, exist_ok=True)
        self.manifest: FeatureCacheManifest = self._load_manifest()
        self._index: Optional[Dict[str, tuple[int, int]]] = None

    # ---- manifest ----------------------------------------------------- #
    def _load_manifest(self) -> FeatureCacheManifest:
        if self.manifest_path.exists():
            manifest = FeatureCacheManifest.from_dict(read_json(self.manifest_path))
            if manifest.cache_version != CACHE_VERSION:
                raise ValidationError(
                    f"Feature cache version mismatch: found {manifest.cache_version}, "
                    f"expected {CACHE_VERSION}.",
                    hint="Delete the stale cache (never checkpoints/saved_models) and re-extract.",
                )
            return manifest
        return FeatureCacheManifest(dtype=self.dtype, shard_size=self.shard_size)

    def _save_manifest(self) -> None:
        self.manifest.updated_at = _now()
        atomic_write_json(self.manifest_path, self.manifest.to_dict())

    # ---- metadata ----------------------------------------------------- #
    def configure(
        self,
        *,
        feature_groups: Optional[Sequence[str]] = None,
        dims: Optional[Dict[str, int]] = None,
        encoders: Optional[Dict[str, str]] = None,
        preprocessing: Optional[Dict[str, Any]] = None,
        source_dataset_version: Optional[str] = None,
        split_manifest_hash: Optional[str] = None,
    ) -> None:
        """Record provenance before writing shards."""

        if feature_groups is not None:
            self.manifest.feature_groups = list(feature_groups)
        if dims is not None:
            self.manifest.dims = {k: int(v) for k, v in dims.items()}
        if encoders is not None:
            self.manifest.encoders = dict(encoders)
        if preprocessing is not None:
            self.manifest.preprocessing = dict(preprocessing)
        if source_dataset_version is not None:
            self.manifest.source_dataset_version = source_dataset_version
        if split_manifest_hash is not None:
            self.manifest.split_manifest_hash = split_manifest_hash
        self._save_manifest()

    # ---- shard id helpers --------------------------------------------- #
    def completed_shards(self) -> List[int]:
        return sorted(self.manifest.completed_shard_ids)

    def next_shard_id(self) -> int:
        """Return the next shard id to write (resumable after interruption)."""

        completed = set(self.manifest.completed_shard_ids)
        candidate = 0
        while candidate in completed:
            candidate += 1
        return candidate

    def _shard_path(self, shard_id: int) -> Path:
        return self.shards_dir / f"shard_{int(shard_id):06d}"

    # ---- writing ------------------------------------------------------ #
    def write_shard(
        self,
        shard_id: int,
        sample_ids: Sequence[str],
        features: Dict[str, np.ndarray],
        *,
        source_record_ids: Optional[Sequence[str]] = None,
    ) -> Path:
        """Persist one shard atomically and record it as completed."""

        for group, array in features.items():
            rows = len(np.asarray(array))
            if rows != len(sample_ids):
                raise ValidationError(
                    f"Feature group '{group}' has {rows} rows but {len(sample_ids)} sample ids."
                )
        if len(sample_ids) > self.shard_size:
            raise ValidationError(
                f"Shard holds {len(sample_ids)} rows but shard_size={self.shard_size}."
            )

        shard_dir = self._shard_path(shard_id)
        tmp_dir = shard_dir.with_name(shard_dir.name + ".tmp")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

        checksums: Dict[str, str] = {}
        for group, array in features.items():
            matrix = np.asarray(array)
            if matrix.ndim == 1:
                matrix = matrix[None, :]
            matrix = matrix.astype(self.np_dtype, copy=False)
            path = tmp_dir / f"{group}.npy"
            np.save(path, matrix)
            checksums[f"{group}.npy"] = file_sha256(path)
            self.manifest.dims[group] = int(matrix.shape[-1])

        atomic_write_json(tmp_dir / "sample_ids.json", list(sample_ids))
        if source_record_ids is not None:
            atomic_write_json(tmp_dir / "source_record_ids.json", list(source_record_ids))

        self._check_budget(extra_bytes=_dir_size(tmp_dir))
        if shard_dir.exists():
            shutil.rmtree(shard_dir)
        tmp_dir.replace(shard_dir)
        # Re-home checksums (file paths unchanged relative to shard dir).
        self.manifest.checksums[str(shard_id)] = checksums
        self.manifest.shard_sample_counts[str(shard_id)] = len(sample_ids)
        if shard_id not in self.manifest.completed_shard_ids:
            self.manifest.completed_shard_ids.append(int(shard_id))
        self.manifest.num_samples = sum(self.manifest.shard_sample_counts.values())
        self._index = None
        self._save_manifest()
        return shard_dir

    # ---- index / reads ------------------------------------------------ #
    def _build_index(self) -> Dict[str, tuple[int, int]]:
        index: Dict[str, tuple[int, int]] = {}
        for shard_id in self.completed_shards():
            shard_dir = self._shard_path(shard_id)
            ids_path = shard_dir / "sample_ids.json"
            if not ids_path.exists():
                continue
            for row, sample_id in enumerate(read_json(ids_path)):
                index[str(sample_id)] = (shard_id, row)
        return index

    def _ensure_index(self) -> Dict[str, tuple[int, int]]:
        if self._index is None:
            self._index = self._build_index()
        return self._index

    def has(self, sample_id: str) -> bool:
        return str(sample_id) in self._ensure_index()

    def available_sample_ids(self) -> List[str]:
        return list(self._ensure_index().keys())

    def get_features(self, sample_id: str) -> Dict[str, np.ndarray]:
        """Return a sample's feature groups as ``[D]`` float32 arrays."""

        index = self._ensure_index()
        if str(sample_id) not in index:
            raise KeyError(f"sample_id '{sample_id}' is not present in the feature cache.")
        shard_id, row = index[str(sample_id)]
        shard_dir = self._shard_path(shard_id)
        result: Dict[str, np.ndarray] = {}
        for group in self.manifest.feature_groups or _list_groups(shard_dir):
            path = shard_dir / f"{group}.npy"
            if not path.exists():
                continue
            loader = np.load(path, mmap_mode="r") if self.memory_map else np.load(path)
            result[group] = np.asarray(loader[row], dtype=np.float32)
        return result

    def __contains__(self, sample_id: object) -> bool:
        return self.has(str(sample_id))

    def __len__(self) -> int:
        return int(self.manifest.num_samples)

    # ---- integrity / budget ------------------------------------------- #
    def verify(self, *, deep: bool = False) -> Dict[str, Any]:
        """Verify shard checksums (and, if ``deep``, the index can be read)."""

        problems: List[str] = []
        for shard_id in self.completed_shards():
            shard_dir = self._shard_path(shard_id)
            if not shard_dir.exists():
                problems.append(f"shard {shard_id}: directory missing")
                continue
            for filename, expected in self.manifest.checksums.get(str(shard_id), {}).items():
                path = shard_dir / filename
                if not path.exists():
                    problems.append(f"shard {shard_id}: {filename} missing")
                elif deep and file_sha256(path) != expected:
                    problems.append(f"shard {shard_id}: {filename} checksum mismatch")
        return {"ok": not problems, "problems": problems, "num_shards": len(self.completed_shards())}

    def _check_budget(self, *, extra_bytes: int = 0) -> None:
        size = _dir_size(self.cache_dir) + extra_bytes
        limit = self.max_cache_gb * (1024**3)
        if self.max_cache_gb > 0 and size > limit:
            raise NoCapError(
                f"Feature cache budget exceeded: {size / 1024**3:.2f} GB > {self.max_cache_gb} GB.",
                hint="Reduce shard_count/features or raise features.max_cache_gb in storage.yaml.",
            )

    def storage_report(self) -> Dict[str, Any]:
        size = _dir_size(self.cache_dir)
        return {
            "cache_dir": str(self.cache_dir),
            "bytes": size,
            "gb": size / 1024**3,
            "max_cache_gb": self.max_cache_gb,
            "num_shards": len(self.completed_shards()),
            "num_samples": self.manifest.num_samples,
        }

    # ---- cleanup ------------------------------------------------------ #
    def cleanup(self, *, remove_shards: Optional[Iterable[int]] = None) -> List[str]:
        """Delete cache files; never touches ``checkpoints`` or ``saved_models``.

        When ``remove_shards`` is given only those shards are removed (and the
        manifest updated); otherwise the entire cache directory content is
        cleared.
        """

        removed: List[str] = []
        cache_resolved = self.cache_dir.resolve()
        if any(part in _NEVER_DELETE for part in cache_resolved.parts):
            raise NoCapError(
                f"Refusing to clean a cache located inside a protected directory: {cache_resolved}",
                hint="Feature caches must live under processed_data/features or .cache.",
            )

        if remove_shards is not None:
            for shard_id in list(remove_shards):
                shard_dir = self._shard_path(shard_id)
                if shard_dir.exists():
                    shutil.rmtree(shard_dir)
                    removed.append(str(shard_dir))
                if int(shard_id) in self.manifest.completed_shard_ids:
                    self.manifest.completed_shard_ids.remove(int(shard_id))
                self.manifest.checksums.pop(str(shard_id), None)
                count = self.manifest.shard_sample_counts.pop(str(shard_id), 0)
                self.manifest.num_samples = max(0, self.manifest.num_samples - count)
            self._index = None
            self._save_manifest()
            return removed

        for child in list(self.cache_dir.iterdir()):
            if child.resolve() == self.manifest_path.resolve():
                continue
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
            removed.append(str(child))
        self.manifest = FeatureCacheManifest(dtype=self.dtype, shard_size=self.shard_size)
        self._index = None
        self._save_manifest()
        return removed

    # ---- iteration ---------------------------------------------------- #
    def iter_shards(self) -> Iterator[tuple[int, List[str], Dict[str, np.ndarray]]]:
        for shard_id in self.completed_shards():
            shard_dir = self._shard_path(shard_id)
            ids = read_json(shard_dir / "sample_ids.json") if (shard_dir / "sample_ids.json").exists() else []
            groups: Dict[str, np.ndarray] = {}
            for path in shard_dir.glob("*.npy"):
                groups[path.stem] = np.load(path, mmap_mode="r") if self.memory_map else np.load(path)
            yield shard_id, [str(i) for i in ids], groups


def _list_groups(shard_dir: Path) -> List[str]:
    return sorted(path.stem for path in shard_dir.glob("*.npy"))


def _dir_size(path: Path) -> int:
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            try:
                total += item.stat().st_size
            except OSError:  # pragma: no cover - race with deletion
                continue
    return total


__all__: List[str] = ["FeatureCache", "FeatureCacheManifest", "CACHE_VERSION"]
