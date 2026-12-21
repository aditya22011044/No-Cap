"""Incremental readers that never load an entire dataset into memory.

The reader prefers ``ijson`` for true incremental JSON parsing. When ``ijson`` is
absent (or a deep nested path is requested without it), a bounded chunked stdlib
scanner is used that only ever holds a single top-level element plus a small read
buffer. JSONL and CSV/TSV streaming use the standard library directly.

An HTTP Range helper is provided for sources that genuinely support byte ranges;
if the server/file does not, a :class:`StreamingNotSupportedError` is raised. No
Kaggle-specific range support is assumed or invented.
"""

from __future__ import annotations

import csv
import json
import os
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any, Optional

from src.utils.errors import DatasetAccessError, StreamingNotSupportedError, ValidationError

__all__ = ["StreamingReader", "supports_range", "open_range"]


def _ijson_available() -> bool:
    try:
        import ijson  # type: ignore import-not-found  # noqa: F401

        return True
    except ImportError:  # pragma: no cover - dependency guard
        return False


class _ChunkedTextReader:
    """A tiny character reader over a text stream with one-char push-back."""

    def __init__(self, fileobj: Any, chunk_size: int = 1 << 16) -> None:
        self._fh = fileobj
        self._chunk_size = chunk_size
        self._buf = ""
        self._idx = 0
        self._eof = False
        self._pushback: list[str] = []

    def read_char(self) -> str:
        """Return the next character or ``""`` at end of stream."""

        if self._pushback:
            return self._pushback.pop()
        if self._idx >= len(self._buf):
            if self._eof:
                return ""
            data = self._fh.read(self._chunk_size)
            if not data:
                self._eof = True
                return ""
            self._buf = data
            self._idx = 0
        ch = self._buf[self._idx]
        self._idx += 1
        return ch

    def unread(self, ch: str) -> None:
        """Push a single character back onto the stream."""

        if ch:
            self._pushback.append(ch)

    def skip_ws(self) -> str:
        """Skip whitespace and return the next non-whitespace character."""

        while True:
            ch = self.read_char()
            if ch == "" or ch not in " \t\r\n":
                return ch


def _capture_value(reader: _ChunkedTextReader, first_char: str) -> str:
    """Consume and return the full text of one JSON value starting at ``first_char``."""

    chars = [first_char]
    if first_char == '"':
        escaped = False
        while True:
            ch = reader.read_char()
            if ch == "":
                raise ValidationError("Unexpected end of stream inside a JSON string.")
            chars.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                break
        return "".join(chars)

    if first_char in "{[":
        depth = 1
        in_string = False
        escaped = False
        while depth > 0:
            ch = reader.read_char()
            if ch == "":
                raise ValidationError("Unexpected end of stream inside a JSON container.")
            chars.append(ch)
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch in "{[":
                depth += 1
            elif ch in "}]":
                depth -= 1
        return "".join(chars)

    # Scalar value terminated by a separator or the enclosing container.
    while True:
        ch = reader.read_char()
        if ch == "" or ch in ",}]":
            if ch in "}]":
                reader.unread(ch)
            break
        chars.append(ch)
    return "".join(chars).strip()


def _iter_json_array_body(reader: _ChunkedTextReader) -> Iterator[Any]:
    """Yield elements of a JSON array whose opening ``[`` has been consumed."""

    while True:
        ch = reader.skip_ws()
        if ch == "":
            raise ValidationError("Unexpected end of stream inside a JSON array.")
        if ch == "]":
            return
        if ch == ",":
            continue
        yield json.loads(_capture_value(reader, ch))
        sep = reader.skip_ws()
        if sep == ",":
            continue
        if sep in ("]", ""):
            return
        raise ValidationError(f"Malformed JSON array separator: {sep!r}.")


def _iter_json_object_body(reader: _ChunkedTextReader) -> Iterator[Any]:
    """Yield values of a JSON object whose opening ``{`` has been consumed."""

    while True:
        ch = reader.skip_ws()
        if ch == "":
            raise ValidationError("Unexpected end of stream inside a JSON object.")
        if ch == "}":
            return
        if ch == ",":
            continue
        if ch != '"':
            raise ValidationError(f"Expected a JSON object key, got {ch!r}.")
        _capture_value(reader, ch)  # key (discarded)
        colon = reader.skip_ws()
        if colon != ":":
            raise ValidationError("Expected ':' after a JSON object key.")
        vch = reader.skip_ws()
        if vch == "":
            raise ValidationError("Unexpected end of stream after a JSON object key.")
        yield json.loads(_capture_value(reader, vch))
        sep = reader.skip_ws()
        if sep == ",":
            continue
        if sep in ("}", ""):
            return
        raise ValidationError(f"Malformed JSON object separator: {sep!r}.")


def _seek_key_then_array(reader: _ChunkedTextReader, key: str) -> Iterator[Any]:
    """Stream the first array whose object key equals ``key``."""

    needle = '"' + key + '"'
    matched = 0
    while True:
        ch = reader.read_char()
        if ch == "":
            raise ValidationError(f"Key {key!r} not found while streaming JSON.")
        if ch == needle[matched]:
            matched += 1
            if matched == len(needle):
                break
        else:
            matched = 1 if ch == needle[0] else 0
    if reader.skip_ws() != ":":
        raise ValidationError(f"Expected ':' after JSON key {key!r}.")
    if reader.skip_ws() != "[":
        raise ValidationError(f"Expected a JSON array value after key {key!r}.")
    return _iter_json_array_body(reader)


def _peek_first_nonspace(path: str) -> str:
    with open(path, "r", encoding="utf-8") as fh:
        while True:
            chunk = fh.read(4096)
            if not chunk:
                return ""
            for ch in chunk:
                if ch not in " \t\r\n\ufeff":
                    return ch


class StreamingReader:
    """Incremental record readers for JSON/JSONL/CSV without full loading."""

    # ---- JSON --------------------------------------------------------------
    def iter_json_array(self, path: str | os.PathLike[str], item_path: Optional[str] = None) -> Iterator[Any]:
        """Stream the elements of a JSON array at ``item_path`` (or top level).

        ``item_path`` uses dotted notation to locate a nested array, e.g.
        ``"annotations"`` or ``"data.items"``. When ``ijson`` is installed it is
        used for true incremental parsing; otherwise a bounded stdlib scanner
        handles a top-level array/object or a single-level nested key.
        """

        target = os.fspath(path)
        if not os.path.exists(target):
            raise DatasetAccessError(f"Annotation file not found: {target}")

        if _ijson_available():
            import ijson  # type: ignore import-not-found

            prefix = f"{item_path}.item" if item_path else "item"
            with open(target, "rb") as fh:
                try:
                    yield from ijson.items(fh, prefix)
                except ijson.JSONError as exc:
                    raise ValidationError(f"Malformed JSON in {target}: {exc}") from exc
            return

        with open(target, "r", encoding="utf-8") as fh:
            reader = _ChunkedTextReader(fh)
            if item_path:
                if "." in item_path:
                    raise DatasetAccessError(
                        "Deep JSON item paths require the optional `ijson` dependency.",
                        hint="Install ijson (`pip install ijson>=3.2`) for nested streaming.",
                        context={"item_path": item_path, "path": target},
                    )
                yield from _seek_key_then_array(reader, item_path)
                return
            first = reader.skip_ws()
            if first == "[":
                yield from _iter_json_array_body(reader)
            elif first == "{":
                yield from _iter_json_object_body(reader)
            else:
                raise ValidationError(f"{target} does not contain a JSON array or object.")

    def iter_json_object(self, path: str | os.PathLike[str]) -> Iterator[Any]:
        """Stream the values of a top-level JSON object (e.g. GQA questions)."""

        target = os.fspath(path)
        if not os.path.exists(target):
            raise DatasetAccessError(f"JSON file not found: {target}")
        if _ijson_available():
            yield from self.iter_json_array(target)
            return
        with open(target, "r", encoding="utf-8") as fh:
            reader = _ChunkedTextReader(fh)
            first = reader.skip_ws()
            if first == "{":
                yield from _iter_json_object_body(reader)
            elif first == "[":
                yield from _iter_json_array_body(reader)
            else:
                raise ValidationError(f"{target} does not contain a JSON object or array.")

    # ---- JSONL -------------------------------------------------------------
    def iter_jsonl(self, path: str | os.PathLike[str]) -> Iterator[Any]:
        """Yield one decoded JSON value per non-empty line."""

        target = os.fspath(path)
        if not os.path.exists(target):
            raise DatasetAccessError(f"JSONL file not found: {target}")
        with open(target, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    yield json.loads(line)

    # ---- CSV / TSV ---------------------------------------------------------
    def iter_csv(
        self, path: str | os.PathLike[str], *, delimiter: str = ",", encoding: str = "utf-8"
    ) -> Iterator[dict[str, Any]]:
        """Stream CSV/TSV rows as dictionaries."""

        target = os.fspath(path)
        if not os.path.exists(target):
            raise DatasetAccessError(f"Delimited file not found: {target}")
        with open(target, "r", encoding=encoding, newline="") as fh:
            yield from csv.DictReader(fh, delimiter=delimiter)

    # ---- Dispatch ----------------------------------------------------------
    def iter_records(self, path: str | os.PathLike[str], format: Optional[str] = None) -> Iterator[Any]:
        """Dispatch to the appropriate reader based on ``format`` or extension."""

        fmt = (format or self._infer_format(os.fspath(path))).lower()
        if fmt in ("json", "json_array"):
            yield from self.iter_json_array(path)
        elif fmt == "json_object":
            yield from self.iter_json_object(path)
        elif fmt in ("jsonl", "ndjson"):
            yield from self.iter_jsonl(path)
        elif fmt == "csv":
            yield from self.iter_csv(path, delimiter=",")
        elif fmt == "tsv":
            yield from self.iter_csv(path, delimiter="\t")
        else:
            raise ValidationError(f"Unsupported streaming format: {format!r}.")

    @staticmethod
    def _infer_format(path: str) -> str:
        lower = path.lower()
        if lower.endswith(".jsonl") or lower.endswith(".ndjson"):
            return "jsonl"
        if lower.endswith(".tsv"):
            return "tsv"
        if lower.endswith(".csv"):
            return "csv"
        if lower.endswith(".json"):
            return "json"
        return "jsonl"


def supports_range(url: str, *, timeout: float = 20.0) -> bool:
    """Return ``True`` if ``url`` advertises HTTP byte-range support."""

    request = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit URL
            if response.status == 206:
                return True
            accept_ranges = response.headers.get("Accept-Ranges", "").lower()
            return "bytes" in accept_ranges
    except (urllib.error.URLError, ValueError):
        return False


def open_range(url: str, start: int, end: int, *, timeout: float = 60.0) -> bytes:
    """Fetch ``[start, end]`` bytes of ``url`` via an HTTP Range request.

    Raises :class:`StreamingNotSupportedError` when the server does not honour
    byte ranges - the caller must not silently fall back to a full download.
    """

    if start < 0 or end < start:
        raise ValidationError(f"Invalid byte range {start}-{end}.")
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310 - explicit URL
            if response.status != 206:
                raise StreamingNotSupportedError(
                    f"Server did not honour Range request for {url} (status {response.status}).",
                    hint="Use a mirror that supports HTTP Range, or enable bounded caching.",
                    context={"url": url, "start": start, "end": end},
                )
            return response.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            raise StreamingNotSupportedError(
                f"Requested range {start}-{end} is not satisfiable for {url}.",
                context={"url": url},
            ) from exc
        raise DatasetAccessError(f"HTTP error fetching range from {url}: {exc}") from exc
    except urllib.error.URLError as exc:
        raise DatasetAccessError(f"Network error fetching range from {url}: {exc}") from exc
