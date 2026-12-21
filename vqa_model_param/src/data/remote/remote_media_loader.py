"""Fetch and decode a single media record on demand, entirely in memory.

Raw media is never persisted permanently. Video decoding requires a seekable
handle, so a temporary scratch file is used and always removed afterwards.
Decoding delegates to Pillow/OpenCV/av when installed; otherwise a clear
:class:`DependencyError` is raised. No data is ever fabricated.
"""

from __future__ import annotations

import os
import tempfile
import urllib.error
import urllib.request
from typing import Any, Optional

from src.utils.errors import (
    DatasetAccessError,
    DependencyError,
    StreamingNotSupportedError,
    ValidationError,
)
from src.utils.io import bytes_sha256

__all__ = ["RemoteMediaLoader"]


class RemoteMediaLoader:
    """Load a single image/video record into memory on demand."""

    def __init__(self, *, timeout: float = 60.0, scratch_dir: Optional[str] = None) -> None:
        self._timeout = timeout
        self._scratch_dir = scratch_dir

    # ---- Byte acquisition --------------------------------------------------
    def fetch_bytes(self, record: dict[str, Any]) -> bytes:
        """Return the raw bytes for ``record`` (from memory or ``url``)."""

        inline = record.get("bytes") or record.get("content")
        if inline is not None:
            return bytes(inline)
        url = (
            record.get("url")
            or record.get("media_url")
            or record.get("download_url")
            or record.get("media_reference")
        )
        if not url or not str(url).lower().startswith(("http://", "https://")):
            raise DatasetAccessError(
                "Record has neither inline bytes nor an HTTP(S) media URL.",
                hint="Resolve the media through the dataset's media provider first.",
                context={"record_keys": sorted(record.keys())},
            )
        request = urllib.request.Request(str(url))
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310 - explicit URL
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (416, 501):
                raise StreamingNotSupportedError(
                    f"Media fetch not supported for {url}: HTTP {exc.code}.",
                    hint="Enable bounded caching or use a mirror that serves this file.",
                    context={"url": str(url)},
                ) from exc
            raise DatasetAccessError(f"HTTP error fetching media {url}: {exc}") from exc
        except urllib.error.URLError as exc:
            raise DatasetAccessError(f"Network error fetching media {url}: {exc}") from exc

    # ---- Image -------------------------------------------------------------
    def load_image(self, record: dict[str, Any]) -> dict[str, Any]:
        """Decode a single image record into an in-memory image object."""

        data = self.fetch_bytes(record)
        result: dict[str, Any] = {
            "sha256": bytes_sha256(data),
            "size_bytes": len(data),
            "media_type": "image",
        }
        try:
            import io

            from PIL import Image  # type: ignore import-not-found

            with Image.open(io.BytesIO(data)) as image:
                image.load()
                result.update(
                    image=image.copy(),
                    width=image.width,
                    height=image.height,
                    mode=image.mode,
                    format=image.format,
                    decoder="PIL",
                )
                return result
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001 - decode failure surfaces clearly
            raise ValidationError(f"Failed to decode image with PIL: {exc}") from exc

        try:
            import cv2  # type: ignore import-not-found
            import numpy as np  # type: ignore import-not-found

            array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if array is None:
                raise ValidationError("OpenCV could not decode the image bytes.")
            height, width = array.shape[:2]
            result.update(
                image=array,
                width=width,
                height=height,
                mode="BGR",
                format=str(record.get("format") or "unknown"),
                decoder="opencv",
            )
            return result
        except ImportError as exc:
            raise DependencyError(
                "No image decoder available (needs Pillow or opencv-python).",
                hint="Install Pillow (`pip install Pillow>=10.3`) or opencv-python-headless.",
            ) from exc

    # ---- Video -------------------------------------------------------------
    def load_video_frames(
        self, record: dict[str, Any], num_frames: int, *, max_frames: int = 64
    ) -> dict[str, Any]:
        """Decode ``num_frames`` evenly-spaced frames from a video record."""

        if num_frames < 1:
            raise ValidationError("num_frames must be >= 1.")
        num_frames = min(num_frames, max_frames)
        data = self.fetch_bytes(record)
        suffix = os.path.splitext(str(record.get("filename") or record.get("url") or "video.mp4"))[1]
        scratch = self._scratch_dir
        if scratch:
            os.makedirs(scratch, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(suffix=suffix or ".mp4", dir=scratch)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            frames = self._decode_frames_cv2(tmp_path, num_frames, record)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        frames.update(sha256=bytes_sha256(data), size_bytes=len(data), media_type="video")
        return frames

    def _decode_frames_cv2(
        self, path: str, num_frames: int, record: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            import cv2  # type: ignore import-not-found
            import numpy as np  # type: ignore import-not-found
        except ImportError as exc:
            raise DependencyError(
                "Video decoding requires opencv-python (or av).",
                hint="Install opencv-python-headless>=4.9 or av>=12.3.",
            ) from exc

        capture = cv2.VideoCapture(path)
        try:
            total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            fps = float(capture.get(cv2.CAP_PROP_FPS)) or 0.0
            indices = self._frame_indices(total, num_frames)
            frames: list[Any] = []
            timestamps: list[float] = []
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok:
                    continue
                frames.append(frame)
                timestamps.append(float(index / fps) if fps > 0 else float(index))
        finally:
            capture.release()
        if not frames:
            raise ValidationError(
                "No frames could be decoded from the video.",
                context={"record_id": record.get("id"), "num_frames": num_frames},
            )
        return {
            "frames": frames,
            "timestamps": timestamps,
            "fps": fps,
            "frame_count": total,
            "decoder": "opencv",
        }

    @staticmethod
    def _frame_indices(total: int, num_frames: int) -> list[int]:
        if total <= 0:
            return list(range(num_frames))
        if num_frames >= total:
            return list(range(total))
        step = total / float(num_frames)
        return [min(total - 1, int(i * step)) for i in range(num_frames)]
