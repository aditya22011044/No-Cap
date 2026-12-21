"""Remote dataset access abstractions.

This module defines the access-mode vocabulary and the abstract contract that
every remote Kaggle-backed dataset accessor implements. Strict streaming is the
first-class strategy: when a source packaging cannot be streamed, an accessor
MUST fail loudly (see :meth:`RemoteDatasetAccess.fail_streaming_unsupported`)
rather than silently downloading the entire dataset.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterator, NoReturn, Optional

from src.utils.errors import StreamingNotSupportedError

__all__ = ["AccessMode", "RemoteDatasetSpec", "RemoteDatasetAccess"]

_DEFAULT_SUGGESTIONS = (
    "Enable bounded caching (access_mode=bounded_cache) to fetch only the required shard "
    "into a size-limited scratch directory, then evict it.",
    "Point the loader at a read-only remote mount if the infrastructure provides one "
    "(access_mode=existing_mount, reuse_existing_mount=true).",
    "Use a streaming mirror that re-hosts individual files and honours HTTP Range requests "
    "(access_mode=streaming_mirror, require_identity_verification=true).",
)


class AccessMode(str, Enum):
    """How a remote dataset may be accessed on this platform."""

    STRICT_STREAMING = "strict_streaming"
    BOUNDED_CACHE = "bounded_cache"
    EXISTING_MOUNT = "existing_mount"
    STREAMING_MIRROR = "streaming_mirror"

    @classmethod
    def from_value(cls, value: str | "AccessMode") -> "AccessMode":
        """Coerce a config string/enum into an :class:`AccessMode`."""

        if isinstance(value, AccessMode):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError as exc:  # pragma: no cover - defensive
            valid = ", ".join(mode.value for mode in cls)
            raise ValueError(f"Unknown access mode {value!r}; expected one of: {valid}.") from exc


@dataclass
class RemoteDatasetSpec:
    """Static description of a remotely-accessed dataset."""

    dataset_id: str
    source: str = "kaggle"
    version: Optional[str] = None
    access: AccessMode = AccessMode.STRICT_STREAMING
    media_provider: Optional[str] = None
    annotation_files: dict[str, str] = field(default_factory=dict)
    license: Optional[str] = None
    provenance: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation of the spec."""

        return {
            "dataset_id": self.dataset_id,
            "source": self.source,
            "version": self.version,
            "access": self.access.value,
            "media_provider": self.media_provider,
            "annotation_files": dict(self.annotation_files),
            "license": self.license,
            "provenance": self.provenance,
        }


class RemoteDatasetAccess(abc.ABC):
    """Abstract, streaming-first accessor for a remote dataset."""

    def __init__(self, spec: RemoteDatasetSpec) -> None:
        self.spec = spec
        self._connected = False

    # ---- Lifecycle ---------------------------------------------------------
    @abc.abstractmethod
    def connect(self) -> bool:
        """Establish (authenticate) access. Returns ``True`` on success."""

    @abc.abstractmethod
    def list_files(self) -> list[str]:
        """Return the remote file paths (relative) known for this dataset."""

    @abc.abstractmethod
    def resolve_file(self, name: str) -> str:
        """Map a logical file name onto its actual remote path."""

    @abc.abstractmethod
    def stream_records(self, name: str) -> Iterator[dict[str, Any]]:
        """Yield records from the annotation file ``name`` incrementally."""

    @abc.abstractmethod
    def stream_media(self, record: dict[str, Any]) -> Iterator[bytes]:
        """Yield raw media bytes for a single record on demand."""

    def close(self) -> None:
        """Release any resources held by this accessor."""

        self._connected = False

    # ---- Capabilities ------------------------------------------------------
    def capability_report(self) -> dict[str, Any]:
        """Return a structured report describing what this source supports."""

        return {
            "dataset_id": self.spec.dataset_id,
            "source": self.spec.source,
            "access_mode": self.spec.access.value,
            "connected": self._connected,
            "supports_record_streaming": False,
            "supports_media_streaming": False,
            "requires_download": True,
            "announcement_files": [],
            "notes": [],
        }

    # ---- Failure helper ----------------------------------------------------
    def fail_streaming_unsupported(
        self,
        file_name: str,
        reason: str,
        suggestions: Optional[list[str]] = None,
    ) -> NoReturn:
        """Raise a loud, actionable error instead of silently downloading.

        Parameters
        ----------
        file_name:
            The file/archive that cannot be streamed.
        reason:
            Why streaming is impossible (e.g. the packaging is a ZIP archive).
        suggestions:
            Optional list of concrete remediation steps. When omitted a set of
            defaults is used.
        """

        tips = list(suggestions) if suggestions else list(_DEFAULT_SUGGESTIONS)
        message = (
            f"Strict streaming is not possible for '{file_name}' in dataset "
            f"'{self.spec.dataset_id}' ({self.spec.source}). Reason: {reason}"
        )
        hint = "Suggested actions: " + " | ".join(tips)
        raise StreamingNotSupportedError(
            message,
            hint=hint,
            context={
                "dataset_id": self.spec.dataset_id,
                "source": self.spec.source,
                "file_name": file_name,
                "access_mode": self.spec.access.value,
            },
        )
