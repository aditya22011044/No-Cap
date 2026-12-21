"""Media upload, storage and reference resolution.

Uploaded media is written to ``<cache>/uploads`` together with a small JSON
sidecar describing it. Downloads/HTTP fetches are deliberately *not* performed
here: a ``media_url`` is passed through to the verification graph as-is, and the
security policy (``send_media_to_external_apis``) is enforced upstream.
"""

from __future__ import annotations

import mimetypes
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from src.utils.errors import ValidationError
from src.utils.io import atomic_write_bytes, atomic_write_json, human_bytes, read_json
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv", ".m4v"}


def infer_media_kind(content_type: Optional[str], filename: Optional[str]) -> str:
    """Return ``"image"`` or ``"video"`` from a content type or filename."""

    ctype = (content_type or "").lower()
    if ctype.startswith("video/"):
        return "video"
    if ctype.startswith("image/"):
        return "image"
    suffix = Path(filename or "").suffix.lower()
    if suffix in _VIDEO_EXTENSIONS:
        return "video"
    return "image"


class MediaService:
    """Persist and resolve uploaded media for analysis requests."""

    def __init__(self, settings: Any) -> None:
        self.settings = settings
        self.paths = settings.paths

    # ------------------------------------------------------------------ #
    # Paths
    # ------------------------------------------------------------------ #
    @property
    def upload_dir(self) -> Path:
        directory = self.paths.uploads
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    def _meta_path(self, file_id: str) -> Path:
        return self.upload_dir / f"{file_id}.json"

    def _data_path(self, file_id: str, suffix: str) -> Path:
        return self.upload_dir / f"{file_id}{suffix}"

    # ------------------------------------------------------------------ #
    # Validation
    # ------------------------------------------------------------------ #
    def validate(self, *, filename: Optional[str], content_type: Optional[str], size_bytes: int) -> str:
        """Validate an upload and return the resolved media kind.

        Raises :class:`ValidationError` (HTTP 422) with an actionable message
        when the upload is too large or of an unsupported type.
        """

        kind = infer_media_kind(content_type, filename)
        allowed = self.settings.allowed_types(kind)
        resolved_type = content_type or mimetypes.guess_type(filename or "")[0]
        if resolved_type and resolved_type not in allowed:
            raise ValidationError(
                f"Unsupported {kind} type '{resolved_type}'.",
                hint=f"Allowed {kind} types: {allowed}.",
                context={"media_kind": kind, "content_type": resolved_type},
            )
        limit = self.settings.max_upload_bytes(kind)
        if size_bytes <= 0:
            raise ValidationError("Uploaded file is empty.", context={"media_kind": kind})
        if size_bytes > limit:
            raise ValidationError(
                f"{kind.capitalize()} exceeds the {human_bytes(limit)} limit.",
                hint="Downscale the file or raise the limit in configs/inference.yaml.",
                context={"media_kind": kind, "size_bytes": size_bytes, "limit_bytes": limit},
            )
        return kind

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save_upload(
        self,
        *,
        filename: Optional[str],
        content_type: Optional[str],
        data: bytes,
    ) -> Dict[str, Any]:
        """Validate, persist and describe an uploaded file."""

        kind = self.validate(filename=filename, content_type=content_type, size_bytes=len(data))
        file_id = "media_" + uuid.uuid4().hex[:20]
        suffix = Path(filename or "").suffix.lower() or (".png" if kind == "image" else ".mp4")
        safe_name = Path(filename.replace("\\", "/")).name if filename else None
        target = self._data_path(file_id, suffix)
        atomic_write_bytes(target, data)
        meta = {
            "file_id": file_id,
            "filename": safe_name,
            "content_type": content_type or mimetypes.guess_type(safe_name or "")[0],
            "media_kind": kind,
            "size_bytes": len(data),
            "stored_path": str(target),
            "created_at": time.time(),
        }
        atomic_write_json(self._meta_path(file_id), meta)
        _logger.info("Stored upload %s (%s, %s).", file_id, kind, human_bytes(len(data)))
        return {
            "file_id": file_id,
            "filename": safe_name,
            "url": self.to_url(file_id),
            "media_type": meta["content_type"],
            "size_bytes": len(data),
        }

    def descriptor(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Return the stored metadata for ``file_id`` (or ``None``)."""

        path = self._meta_path(file_id)
        if not path.exists():
            return None
        try:
            data = read_json(path)
        except Exception as exc:  # noqa: BLE001 - corrupt sidecar must not crash the API
            _logger.warning("Could not read upload metadata %s: %s", path, exc)
            return None
        return data if isinstance(data, dict) else None

    def stored_path(self, file_id: str) -> Optional[Path]:
        """Return the on-disk path of an uploaded file (or ``None``)."""

        descriptor = self.descriptor(file_id)
        if not descriptor:
            return None
        stored = descriptor.get("stored_path")
        path = Path(str(stored)) if stored else None
        return path if path and path.exists() else None

    def to_url(self, file_id: str) -> str:
        """Return the backend URL serving ``file_id``."""

        prefix = str(getattr(self.settings, "api_prefix", "/api")).rstrip("/")
        return f"{prefix}/upload/files/{file_id}"

    # ------------------------------------------------------------------ #
    # Reference resolution
    # ------------------------------------------------------------------ #
    def resolve(
        self,
        *,
        file_id: Optional[str] = None,
        media_url: Optional[str] = None,
        default_media_type: str = "image",
    ) -> Dict[str, Any]:
        """Resolve a request's media into ``{reference, media_type, url}``.

        ``file_id`` takes precedence over ``media_url``. At least one is required.
        """

        if file_id:
            descriptor = self.descriptor(file_id)
            if descriptor is None:
                raise ValidationError(
                    f"Unknown file_id '{file_id}'.",
                    hint="Upload the media first (POST /api/upload/image or /video).",
                    context={"file_id": file_id},
                )
            stored = self.stored_path(file_id)
            reference = str(stored) if stored else str(descriptor.get("stored_path"))
            return {
                "reference": reference,
                "media_type": str(descriptor.get("media_kind", default_media_type)),
                "url": self.to_url(file_id),
            }
        if media_url:
            return {
                "reference": str(media_url),
                "media_type": infer_media_kind(None, media_url),
                "url": str(media_url),
            }
        raise ValidationError(
            "No media supplied.",
            hint="Provide either a 'file_id' (from an upload) or a 'media_url'.",
        )

    # ------------------------------------------------------------------ #
    # Housekeeping
    # ------------------------------------------------------------------ #
    def cleanup_expired(self, *, now: Optional[float] = None) -> int:
        """Delete uploads older than the configured retention window."""

        ttl = int(getattr(self.settings, "upload_cleanup_after_seconds", 86_400) or 86_400)
        reference_time = now if now is not None else time.time()
        removed = 0
        for sidecar in self.upload_dir.glob("media_*.json"):
            try:
                descriptor = read_json(sidecar)
            except Exception:  # noqa: BLE001 - skip unreadable sidecars
                continue
            created = float(descriptor.get("created_at", 0) or 0)
            if reference_time - created < ttl:
                continue
            stored = descriptor.get("stored_path")
            for path in (Path(str(stored)) if stored else None, sidecar):
                if path and path.exists():
                    try:
                        path.unlink()
                        removed += 1
                    except OSError:  # pragma: no cover - defensive
                        pass
        if removed:
            _logger.info("Cleaned up %d expired upload files.", removed)
        return removed


__all__ = ["MediaService", "infer_media_kind"]
