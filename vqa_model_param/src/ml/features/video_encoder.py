"""Per-frame video embeddings with configurable frame budgets.

Frames are sampled to a budget (default 16, minimum 8, maximum 32, optionally
adaptive) and embedded with the shared :class:`ImageEncoder`. The encoded
``[T, D]`` matrix and its timestamps feed the video verifier's temporal encoder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.ml.features.image_encoder import ImageEncoder
from src.utils.errors import DependencyError

#: Safety cap on decoded frames when a container reports an unknown frame count.
_MAX_DECODE_FRAMES = 3000


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


class VideoEncoder:
    """Sample video frames to a budget and embed each frame."""

    def __init__(
        self,
        image_encoder: ImageEncoder,
        *,
        default_frames: int = 16,
        minimum_frames: int = 8,
        maximum_frames: int = 32,
        adaptive_sampling: bool = True,
    ) -> None:
        self.image_encoder = image_encoder
        self.default_frames = int(default_frames)
        self.minimum_frames = int(minimum_frames)
        self.maximum_frames = int(maximum_frames)
        self.adaptive_sampling = bool(adaptive_sampling)
        if not (0 < self.minimum_frames <= self.default_frames <= self.maximum_frames):
            raise ValueError(
                "Frame budget must satisfy 0 < minimum <= default <= maximum; got "
                f"{self.minimum_frames}/{self.default_frames}/{self.maximum_frames}."
            )

    # ------------------------------------------------------------------ #
    def plan_frame_count(self, num_frames: int) -> int:
        """Return the number of frames to sample for a clip of ``num_frames``."""

        if num_frames <= 0:
            return 0
        if num_frames <= self.minimum_frames:
            return num_frames
        if num_frames <= self.default_frames:
            return num_frames
        if not self.adaptive_sampling:
            return self.default_frames
        extra = min(self.maximum_frames - self.default_frames, num_frames - self.default_frames)
        return _clamp(self.default_frames + extra, self.default_frames, self.maximum_frames)

    def plan_frame_indices(self, num_frames: int) -> List[int]:
        """Return sorted, evenly spaced frame indices within the budget."""

        count = self.plan_frame_count(num_frames)
        if count <= 0:
            return []
        if count >= num_frames:
            return list(range(num_frames))
        indices = np.linspace(0, num_frames - 1, num=count)
        return sorted({int(round(i)) for i in indices})

    # ------------------------------------------------------------------ #
    def encode_frames(
        self,
        frames: Sequence[Any],
        timestamps: Optional[Sequence[float]] = None,
    ) -> Dict[str, Any]:
        """Embed already-decoded frames (PIL images / arrays)."""

        embeddings = self.image_encoder.encode_images(list(frames))
        if timestamps is None:
            stamps = list(range(len(frames)))
        else:
            stamps = [float(t) for t in timestamps]
        return {
            "video_frame_features": embeddings,
            "timestamps": stamps,
            "attention_mask": [1] * len(frames),
            "dim": int(embeddings.shape[-1]) if embeddings.size else self.image_encoder.dim,
        }

    def encode_video(self, path: str | Path) -> Dict[str, Any]:
        """Decode and embed a video file, honouring the frame budget."""

        frames, timestamps = self._decode(path)
        return self.encode_frames(frames, timestamps)

    def _decode(self, path: str | Path) -> tuple[List[Any], List[float]]:
        try:
            import av
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "PyAV ('av') is required to decode video files.",
                hint="Install av>=12.3 or pass pre-decoded frames to encode_frames().",
            ) from exc

        source = str(path)
        if not Path(source).exists():
            raise DependencyError(f"Video file not found: {source}")

        with av.open(source) as container:
            stream = container.streams.video[0]
            fps = float(stream.average_rate) if stream.average_rate else 25.0
            duration = float(stream.duration * stream.time_base) if stream.duration else 0.0
            declared = int(stream.frames) if stream.frames else int(duration * fps)
            targets = set(self.plan_frame_indices(declared)) if declared > 0 else None

            frames: List[Any] = []
            timestamps: List[float] = []
            for index, frame in enumerate(container.decode(stream)):
                if index >= _MAX_DECODE_FRAMES:
                    break
                if targets is not None and index not in targets:
                    continue
                frames.append(frame.to_image())
                timestamps.append(float(frame.time) if frame.time is not None else index / fps)

        if targets is None and frames:  # unknown length: subsample after full decode
            count = self.plan_frame_count(len(frames))
            keep = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, num=count)})
            frames = [frames[i] for i in keep]
            timestamps = [timestamps[i] for i in keep]
        return frames, timestamps

    def describe(self) -> Dict[str, Any]:
        return {
            "encoder": "video",
            "default_frames": self.default_frames,
            "minimum_frames": self.minimum_frames,
            "maximum_frames": self.maximum_frames,
            "adaptive_sampling": self.adaptive_sampling,
        }


__all__: List[str] = ["VideoEncoder"]
