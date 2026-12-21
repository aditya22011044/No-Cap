"""IO helpers: atomic JSON/JSONL/Parquet writes, hashing and safe paths."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from src.utils.errors import ValidationError


def atomic_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    """Write bytes to ``path`` atomically (temp file in same dir + replace)."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def atomic_write_text(path: str | os.PathLike[str], text: str, *, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: str | os.PathLike[str], obj: Any, *, indent: int = 2) -> Path:
    return atomic_write_text(path, json.dumps(obj, indent=indent, ensure_ascii=False, default=str))


def read_json(path: str | os.PathLike[str]) -> Any:
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def write_jsonl(path: str | os.PathLike[str], records: Iterable[dict[str, Any]]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(rec, ensure_ascii=False, default=str) for rec in records]
    return atomic_write_text(target, "\n".join(lines) + ("\n" if lines else ""))


def read_jsonl(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def file_sha256(path: str | os.PathLike[str], *, chunk_size: int = 1 << 20) -> str:
    """Compute a streaming SHA-256 digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def bytes_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_hash(obj: Any) -> str:
    """Hash an arbitrary JSON-serialisable object deterministically."""

    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()


def safe_join(base: str | os.PathLike[str], candidate: str) -> Path:
    """Join ``candidate`` onto ``base``, rejecting path traversal."""

    base_path = Path(base).resolve()
    target = (base_path / candidate).resolve()
    if base_path != target and base_path not in target.parents:
        raise ValidationError(f"Path traversal detected: {candidate!r} escapes {base_path}.")
    return target


def ensure_within(path: str | os.PathLike[str], root: str | os.PathLike[str]) -> Path:
    """Return ``path`` if it lies inside ``root`` (post-resolution), else raise."""

    root_path = Path(root).resolve()
    target = Path(path).resolve()
    if target != root_path and root_path not in target.parents:
        raise ValidationError(f"{target} is outside the permitted root {root_path}.")
    return target


def human_bytes(num: int) -> str:
    step = 1024.0
    value = float(num)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < step:
            return f"{value:.2f} {unit}"
        value /= step
    return f"{value:.2f} PB"
