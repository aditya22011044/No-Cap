"""Leakage control: media identity, duplicate detection and group-based splits.

The central idea is that *all* claims about one piece of media must live in the
same split, otherwise a model can memorise an image in train and be "tested" on
another claim about the same image. To achieve this we:

1. Compute a **canonical media id** for every record.
2. Detect duplicates with exact file hashing, perceptual hashing (images) and a
   lightweight video identity, including across datasets.
3. Assign splits by **group** (canonical media id, with counterfactual pair ids
   merged) using the configured ratios.
4. Persist an **immutable** split manifest plus its fingerprint.

External benchmarks (HalluSegBench, HallusionBench) are always kept independent
(assigned to the ``test`` split) and are never mixed into the training pool.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from src.data.schema import NOCAPBenchRecord
from src.utils.errors import ValidationError
from src.utils.io import atomic_write_json, file_sha256, read_json, stable_hash
from src.utils.logging_utils import get_logger

__all__ = [
    "DEFAULT_RATIOS",
    "EXTERNAL_BENCHMARK_DATASETS",
    "canonical_media_id",
    "normalize_media_id",
    "hash_file",
    "perceptual_hash",
    "hamming_distance",
    "video_identity",
    "exact_duplicates",
    "perceptual_duplicates",
    "cross_dataset_duplicates",
    "assign_splits",
    "split_fingerprint",
    "write_split_manifest",
    "read_split_manifest",
    "build_leakage_audit",
    "leakage_report",
]

_LOGGER = get_logger(__name__)

DEFAULT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "validation": 0.10,
    "calibration": 0.10,
    "test": 0.10,
}

EXTERNAL_BENCHMARK_DATASETS = {"hallusegbench", "hallusionbench"}

RecordLike = Union[NOCAPBenchRecord, dict[str, Any]]
MediaIdSource = Union[str, os.PathLike[str], RecordLike]


# --------------------------------------------------------------------------- #
# Canonical media identity
# --------------------------------------------------------------------------- #
def normalize_media_id(value: Optional[str]) -> str:
    """Normalise a raw media identifier to a stable, case-insensitive token."""

    if value is None:
        return ""
    text = str(value).strip().replace("\\", "/")
    name = Path(text).name
    stem = Path(name).stem
    return stem.lower()


def canonical_media_id(source: MediaIdSource) -> str:
    """Derive a canonical media id from a record/path/string.

    Preference order for records: ``canonical_media_id`` -> ``image_id`` ->
    ``video_id`` -> ``media_reference`` (basename). The result is never empty for
    a non-empty input; an empty string means the record carries no media pointer.
    """

    if isinstance(source, NOCAPBenchRecord):
        data: dict[str, Any] = source.to_dict()
    elif isinstance(source, dict):
        data = source
    else:
        return normalize_media_id(str(source))

    for key in ("canonical_media_id", "image_id", "video_id", "media_id", "media_reference"):
        candidate = normalize_media_id(data.get(key))
        if candidate:
            return candidate
    return ""


# --------------------------------------------------------------------------- #
# Exact + perceptual hashing
# --------------------------------------------------------------------------- #
def hash_file(path: str | os.PathLike[str]) -> str:
    """Return the exact SHA-256 digest of a file."""

    return file_sha256(path)


def perceptual_hash(path: str | os.PathLike[str], *, hash_size: int = 8) -> Optional[str]:
    """Return a perceptual hash of an image, or ``None`` if it cannot be computed.

    ``imagehash`` (perceptual pHash) is preferred. When it is unavailable a
    *documented* fallback computes a simple average-hash (aHash) from a Pillow
    grayscale thumbnail. If Pillow is also missing, ``None`` is returned and the
    caller MUST treat the hash as "not computed" - never as "not a duplicate".
    """

    try:
        import imagehash  # type: ignore import-not-found
        from PIL import Image

        with Image.open(path) as image:
            return f"phash:{imagehash.phash(image, hash_size=hash_size)}"
    except ImportError:
        return _average_hash_fallback(path, hash_size)
    except Exception:  # noqa: BLE001 - unreadable image -> unknown hash
        return None


def _average_hash_fallback(path: str | os.PathLike[str], hash_size: int) -> Optional[str]:
    """Fallback aHash using Pillow only (documented, deterministic)."""

    try:
        from PIL import Image
    except ImportError:  # pragma: no cover - both deps missing
        return None
    try:
        with Image.open(path) as image:
            small = image.convert("L").resize((hash_size, hash_size), Image.Resampling.LANCZOS)
            pixels = list(small.getdata())
    except Exception:  # noqa: BLE001 - unreadable image -> unknown hash
        return None
    if not pixels:
        return None
    average = sum(pixels) / len(pixels)
    bits = "".join("1" if value > average else "0" for value in pixels)
    return f"ahash{hash_size}:{int(bits, 2):0{hash_size * hash_size // 4}x}"


def hamming_distance(left: str, right: str) -> int:
    """Return the bit-distance between two perceptual hashes (``-1`` if incompatible)."""

    try:
        left_bits = int(left.split(":", 1)[1], 16) if ":" in left else int(left, 16)
        right_bits = int(right.split(":", 1)[1], 16) if ":" in right else int(right, 16)
    except (ValueError, IndexError):
        return -1
    return bin(left_bits ^ right_bits).count("1")


def video_identity(path: str | os.PathLike[str], *, chunk_bytes: int = 1 << 20) -> dict[str, Any]:
    """A cheap, stable identity for a video file.

    Uses the byte size plus SHA-256 of the first and last chunks (cheap for large
    files) and, when OpenCV is present, the frame count/fps. Missing OpenCV is
    not an error - duration metadata is simply omitted.
    """

    target = Path(path)
    identity: dict[str, Any] = {"path": str(target), "name": target.name}
    try:
        size = target.stat().st_size
        head = _read_chunk(target, 0, chunk_bytes)
        tail = _read_chunk(target, max(0, size - chunk_bytes), chunk_bytes)
        identity["size"] = size
        identity["hash"] = stable_hash({"size": size, "head": head.hex(), "tail": tail.hex()})
    except OSError:
        identity["hash"] = None
    identity.update(_video_metadata(target))
    return identity


def _read_chunk(path: Path, offset: int, size: int) -> bytes:
    with path.open("rb") as handle:
        handle.seek(offset)
        return handle.read(size)


def _video_metadata(path: Path) -> dict[str, Any]:
    try:
        import cv2  # type: ignore import-not-found
    except ImportError:
        return {}
    try:
        capture = cv2.VideoCapture(str(path))
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        capture.release()
    except Exception:  # noqa: BLE001 - metadata is optional
        return {}
    duration = frames / fps if fps else None
    return {"num_frames": int(frames), "fps": fps or None, "duration_seconds": duration}


# --------------------------------------------------------------------------- #
# Duplicate detection
# --------------------------------------------------------------------------- #
def exact_duplicates(paths: Iterable[str | os.PathLike[str]]) -> list[list[str]]:
    """Group files that are byte-for-byte identical (size pre-filter + SHA-256)."""

    by_size: dict[int, list[Path]] = defaultdict(list)
    for path in paths:
        target = Path(path)
        try:
            by_size[target.stat().st_size].append(target)
        except OSError:
            continue
    groups: list[list[str]] = []
    for candidates in by_size.values():
        if len(candidates) < 2:
            continue
        by_hash: dict[str, list[str]] = defaultdict(list)
        for candidate in candidates:
            try:
                by_hash[hash_file(candidate)].append(str(candidate))
            except OSError:
                continue
        groups.extend(sorted(group) for group in by_hash.values() if len(group) > 1)
    return groups


def perceptual_duplicates(
    paths: Iterable[str | os.PathLike[str]], *, threshold: int = 6
) -> list[tuple[str, str, int]]:
    """Return near-duplicate image pairs ``(a, b, distance)`` within ``threshold``."""

    hashed: list[tuple[str, str]] = []
    for path in paths:
        digest = perceptual_hash(path)
        if digest is not None:
            hashed.append((str(path), digest))
    pairs: list[tuple[str, str, int]] = []
    for i in range(len(hashed)):
        for j in range(i + 1, len(hashed)):
            distance = hamming_distance(hashed[i][1], hashed[j][1])
            if 0 <= distance <= threshold:
                pairs.append((hashed[i][0], hashed[j][0], distance))
    return pairs


def cross_dataset_duplicates(
    per_dataset: dict[str, Iterable[str | os.PathLike[str]]],
) -> list[dict[str, Any]]:
    """Find exact-duplicate media spanning two or more datasets."""

    owners: dict[str, set[str]] = defaultdict(set)
    exemplars: dict[str, str] = {}
    for dataset, paths in per_dataset.items():
        for path in paths:
            try:
                digest = hash_file(path)
            except OSError:
                continue
            owners[digest].add(dataset)
            exemplars.setdefault(digest, str(path))
    rows: list[dict[str, Any]] = []
    for digest, datasets in owners.items():
        if len(datasets) > 1:
            ordered = sorted(datasets)
            rows.append(
                {
                    "kind": "exact_cross_dataset",
                    "dataset_a": ordered[0],
                    "reference_a": exemplars[digest],
                    "dataset_b": ",".join(ordered[1:]),
                    "reference_b": digest[:16],
                    "detail": f"{len(datasets)} datasets share media {digest[:12]}",
                }
            )
    return rows


# --------------------------------------------------------------------------- #
# Group-based splitting
# --------------------------------------------------------------------------- #
@dataclass
class _DisjointSet:
    parent: dict[str, str] = field(default_factory=dict)

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        root_l, root_r = self.find(left), self.find(right)
        if root_l != root_r:
            self.parent[root_r] = root_l


def assign_splits(
    records: Iterable[NOCAPBenchRecord],
    *,
    ratios: Optional[dict[str, float]] = None,
    seed: str = "nocap-bench-splits",
    keep_pairs_together: bool = True,
    external_datasets: Optional[set[str]] = None,
    external_split: str = "test",
) -> dict[str, str]:
    """Assign every record a split, keeping all claims for one media together.

    Counterfactual pairs (records sharing a ``pair_id``) are merged into one group
    when ``keep_pairs_together`` is set. External benchmarks are forced into
    ``external_split`` and excluded from the ratio pool.
    """

    ratios = dict(ratios or DEFAULT_RATIOS)
    externals = external_datasets if external_datasets is not None else EXTERNAL_BENCHMARK_DATASETS
    assignment: dict[str, str] = {}

    ds = _DisjointSet()
    group_of: dict[str, str] = {}
    group_counts: dict[str, int] = defaultdict(int)

    for record in records:
        if record.source_dataset in externals:
            assignment[record.sample_id] = external_split
            continue
        media_key = canonical_media_id(record) or record.sample_id
        node = f"media:{media_key}"
        ds.find(node)
        if keep_pairs_together and record.pair_id:
            pair_node = f"pair:{record.pair_id}"
            ds.find(pair_node)
            ds.union(node, pair_node)
        group_of[record.sample_id] = node

    for sample_id, node in group_of.items():
        root = ds.find(node)
        group_counts[root] += 1
        assignment[sample_id] = root  # temporary: store group root

    ordered_groups = sorted(group_counts.items(), key=lambda item: stable_hash([seed, item[0]]))
    total = sum(group_counts.values())
    targets = _split_targets(ratios, total)
    split_names = list(targets)
    fills = {name: 0 for name in split_names}
    group_split: dict[str, str] = {}
    cursor = 0
    for root, _count in ordered_groups:
        name = split_names[cursor]
        if fills[name] >= targets[name] and cursor < len(split_names) - 1:
            cursor += 1
            name = split_names[cursor]
        group_split[root] = name
        fills[name] += group_counts[root]

    for sample_id, node in group_of.items():
        assignment[sample_id] = group_split[ds.find(node)]
    return assignment


def _split_targets(ratios: dict[str, float], total: int) -> dict[str, int]:
    names = list(ratios)
    raw = {name: ratios[name] * total for name in names}
    targets = {name: int(raw[name]) for name in names}
    remainder = total - sum(targets.values())
    for name in sorted(names, key=lambda n: raw[n] - targets[n], reverse=True)[:remainder]:
        targets[name] += 1
    return targets


def split_fingerprint(assignment: dict[str, str]) -> str:
    """Return a stable fingerprint of a split assignment."""

    return stable_hash(sorted(assignment.items()))


def write_split_manifest(
    assignment: dict[str, str],
    path: str | os.PathLike[str],
    *,
    ratios: Optional[dict[str, float]] = None,
    force: bool = False,
) -> dict[str, Any]:
    """Persist an immutable split manifest (refuses to overwrite a different one)."""

    fingerprint = split_fingerprint(assignment)
    counts: dict[str, int] = defaultdict(int)
    for split in assignment.values():
        counts[split] += 1

    target = Path(path)
    if target.exists() and not force:
        existing = read_json(target)
        if existing.get("fingerprint") != fingerprint:
            raise ValidationError(
                f"Split manifest at {target} already exists with a different fingerprint.",
                hint="Pass force=True only if you intend to regenerate the split.",
            )

    manifest = {
        "fingerprint": fingerprint,
        "ratios": dict(ratios or DEFAULT_RATIOS),
        "num_samples": len(assignment),
        "split_counts": dict(counts),
        "assignment": assignment,
    }
    atomic_write_json(target, manifest)
    return manifest


def read_split_manifest(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read a split manifest, verifying its fingerprint."""

    manifest = read_json(path)
    if not isinstance(manifest, dict) or "assignment" not in manifest:
        raise ValidationError(f"Invalid split manifest: {path}")
    expected = split_fingerprint(manifest["assignment"])
    if manifest.get("fingerprint") != expected:
        raise ValidationError(f"Split manifest fingerprint mismatch: {path}")
    return manifest


# --------------------------------------------------------------------------- #
# Audit helpers
# --------------------------------------------------------------------------- #
def _collect_media(adapters: dict[str, Any], max_files: int) -> dict[str, list[str]]:
    """Collect a bounded list of media files per dataset from adapter helpers."""

    per_dataset: dict[str, list[str]] = {}
    for name, adapter in adapters.items():
        paths: list[str] = []
        for method in ("media_files", "image_files", "video_files", "example_files"):
            func = getattr(adapter, method, None)
            if callable(func):
                try:
                    paths = [str(p) for p in func()]
                except Exception:  # noqa: BLE001 - best-effort collection
                    paths = []
                if paths:
                    break
        per_dataset[name] = paths[:max_files]
    return per_dataset


def build_leakage_audit(
    adapters: dict[str, Any], *, max_files: int = 2000, perceptual_threshold: int = 6
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute a leakage report and duplicate-candidate rows for the audit.

    Returns ``(report, rows)`` where ``rows`` match the ``duplicate_candidates.csv``
    schema used by :mod:`src.data.audit`.
    """

    per_dataset = _collect_media(adapters, max_files)
    all_paths = [path for paths in per_dataset.values() for path in paths]

    exact_groups = exact_duplicates(all_paths)
    rows: list[dict[str, Any]] = []
    for group in exact_groups:
        rows.append(
            {
                "kind": "exact_within_pool",
                "dataset_a": "",
                "reference_a": group[0],
                "dataset_b": "",
                "reference_b": group[1] if len(group) > 1 else "",
                "detail": f"{len(group)} identical files",
            }
        )
    rows.extend(cross_dataset_duplicates(per_dataset))

    image_paths = [p for p in all_paths if Path(p).suffix.lower() in {".jpg", ".jpeg", ".png"}]
    perceptual_pairs = perceptual_duplicates(image_paths, threshold=perceptual_threshold)
    for left, right, distance in perceptual_pairs[: max_files]:
        rows.append(
            {
                "kind": "perceptual_near_duplicate",
                "dataset_a": "",
                "reference_a": left,
                "dataset_b": "",
                "reference_b": right,
                "detail": f"hamming={distance}",
            }
        )

    report = {
        "computed": True,
        "files_scanned": len(all_paths),
        "per_dataset": {name: len(paths) for name, paths in per_dataset.items()},
        "exact_groups": len(exact_groups),
        "perceptual_pairs": len(perceptual_pairs),
        "cross_dataset_candidates": sum(
            1 for row in rows if row["kind"] == "exact_cross_dataset"
        ),
        "perceptual_threshold": perceptual_threshold,
        "note": "Perceptual hashing uses imagehash/pHash; aHash fallback when unavailable.",
    }
    return report, rows


def leakage_report(adapters: dict[str, Any], *, max_files: int = 2000) -> dict[str, Any]:
    """Convenience wrapper returning only the leakage report dict."""

    report, _rows = build_leakage_audit(adapters, max_files=max_files)
    return report


def iter_files(root: str | os.PathLike[str], extensions: Iterable[str]) -> Iterator[Path]:
    """Yield files under ``root`` matching any of ``extensions`` (recursively)."""

    base = Path(root)
    if not base.exists():
        return
    wanted = {ext.lower() for ext in extensions}
    for path in base.rglob("*"):
        if path.is_file() and path.suffix.lower() in wanted:
            yield path
