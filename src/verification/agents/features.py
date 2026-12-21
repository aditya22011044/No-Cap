"""Inference-time feature assembly for the trained verification heads.

The trained heads (``uncertainty_classifier``, ``hallucination_classifier``,
``grounding_verifier`` and ``video_verifier``) consume *feature vectors* produced
by the foundation encoders (CLIP, sentence-transformers, the quality extractor).
Training builds these vectors offline (notebook 04); at inference time this
module rebuilds them from the media reference so the graph nodes can call the
heads with ``predict(features)`` instead of a media path.

Assembly is intentionally best-effort and *never* fabricates features:

* a feature group is included only when its encoder is provisioned and succeeds
  — otherwise the group is omitted and the architecture zero-fills it (the
  architectures are written to tolerate absent groups);
* when the primary image group (``clip_features``) cannot be produced the
  builders raise :class:`ModelNotReadyError` so the calling node degrades to its
  deterministic heuristic instead of running a head on constant input.

This mirrors the project contract: real features on a fully-provisioned host
(e.g. the GPU cluster) and a clean heuristic fallback locally until the
foundation encoders are installed.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from src.ml.features.grounding_features import GroundingFeatureExtractor
from src.ml.features.image_encoder import ImageEncoder
from src.ml.features.quality_features import QualityFeatureExtractor
from src.ml.features.text_encoder import TextEncoder
from src.ml.features.video_encoder import VideoEncoder
from src.utils.errors import DependencyError, ModelNotReadyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

#: Primary image feature group; its encoder gates every image head.
PRIMARY_IMAGE_GROUP = "clip_features"

_IMAGE_ENCODER: Optional[ImageEncoder] = None
_TEXT_ENCODER: Optional[TextEncoder] = None
_QUALITY = QualityFeatureExtractor()
_GROUNDING = GroundingFeatureExtractor()


# --------------------------------------------------------------------------- #
# Encoder access (lazy, cached)
# --------------------------------------------------------------------------- #
def _image_encoder() -> ImageEncoder:
    global _IMAGE_ENCODER
    if _IMAGE_ENCODER is None:
        _IMAGE_ENCODER = ImageEncoder()
    return _IMAGE_ENCODER


def _text_encoder() -> TextEncoder:
    global _TEXT_ENCODER
    if _TEXT_ENCODER is None:
        _TEXT_ENCODER = TextEncoder()
    return _TEXT_ENCODER


def shared_image_encoder() -> ImageEncoder:
    """Return the process-wide CLIP image encoder (lazy, cached)."""

    return _image_encoder()


def shared_text_encoder() -> TextEncoder:
    """Return the process-wide sentence-transformer text encoder (lazy, cached)."""

    return _text_encoder()


def _row(vector: Any) -> np.ndarray:
    """Return ``vector`` as a single-sample ``[1, D]`` float32 array."""

    array = np.asarray(vector, dtype=np.float32)
    if array.ndim == 1:
        array = array[None, :]
    return array


def load_image(reference: str) -> Any:
    """Load ``reference`` (path, ``data:`` URL or ``http(s)`` URL) as RGB PIL."""

    from PIL import Image

    text = str(reference)
    path = Path(text)
    if path.exists():
        return Image.open(path).convert("RGB")
    if text.startswith("data:"):
        _, _, payload = text.partition(",")
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if text.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(text, timeout=20) as response:  # noqa: S310 - operator-supplied reference
            return Image.open(io.BytesIO(response.read())).convert("RGB")
    raise DependencyError(f"Could not load media reference '{text}' as an image.")


# --------------------------------------------------------------------------- #
# Individual feature groups
# --------------------------------------------------------------------------- #
def clip_vector(image: Any) -> Optional[np.ndarray]:
    """Return the CLIP image embedding ``[1, D]`` or ``None`` when unavailable."""

    try:
        return _row(_image_encoder().encode_image(image))
    except DependencyError as exc:
        _logger.info("clip_features unavailable: %s", exc)
        return None
    except Exception as exc:  # noqa: BLE001 - defensive
        _logger.warning("clip_features failed: %s", exc)
        return None


def text_vector(texts: Sequence[Optional[str]]) -> Optional[np.ndarray]:
    """Return the claim/question text embedding ``[1, D]`` or ``None``."""

    items = [str(t) for t in (texts or []) if t]
    if not items:
        return None
    try:
        return _row(_text_encoder().encode_one(items[0]))
    except DependencyError as exc:
        _logger.info("text_features unavailable: %s", exc)
        return None
    except Exception as exc:  # noqa: BLE001 - defensive
        _logger.warning("text_features failed: %s", exc)
        return None


def quality_vector(image: Any) -> np.ndarray:
    """Return the image-quality feature vector ``[1, D]`` (always available)."""

    return _row(_QUALITY.to_vector(_QUALITY.compute(image)))


def detection_vector(
    detections: Sequence[Dict[str, Any]], *, image_size: Optional[tuple[int, int]] = None
) -> Optional[np.ndarray]:
    """Return grounding ``detection_features`` from raw detector outputs."""

    boxes: list = []
    scores: list = []
    for detection in detections or []:
        if not isinstance(detection, dict):
            continue
        box = detection.get("box") or detection.get("bbox") or detection.get("coordinates")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            boxes.append([float(v) for v in box])
        scores.append(float(detection.get("score", detection.get("confidence", 0.5)) or 0.5))
    if not boxes and not scores:
        return None
    features = _GROUNDING.compute(boxes=boxes, scores=scores, image_size=image_size)
    return _row(_GROUNDING.to_vector(features))


# --------------------------------------------------------------------------- #
# Composite builders
# --------------------------------------------------------------------------- #
def build_image_features(
    media_reference: str,
    *,
    texts: Sequence[Optional[str]] = (),
    detection_features: Optional[Sequence[float]] = None,
    segmentation_features: Optional[Sequence[float]] = None,
    require: Sequence[str] = (PRIMARY_IMAGE_GROUP,),
) -> Dict[str, Any]:
    """Assemble a single-sample feature dict for the image heads.

    Raises :class:`ModelNotReadyError` when none of the ``require`` groups can be
    produced, so the caller can degrade to its heuristic instead of running a
    head on partial/zero input.
    """

    features: Dict[str, Any] = {}

    image = None
    try:
        image = load_image(media_reference)
    except Exception as exc:  # noqa: BLE001 - degraded, not fatal here
        _logger.warning("Could not load image '%s': %s", media_reference, exc)

    if image is not None:
        clip = clip_vector(image)
        if clip is not None:
            features["clip_features"] = clip
        features["quality_features"] = quality_vector(image)

    text = text_vector(texts)
    if text is not None:
        features["text_features"] = text

    if detection_features is not None:
        features["detection_features"] = _row(detection_features)
    if segmentation_features is not None:
        features["segmentation_features"] = _row(segmentation_features)

    if require and not (set(features) & set(require)):
        raise ModelNotReadyError(
            "Inference feature encoders are unavailable; cannot run the trained head.",
            hint="Provision the foundation encoders (CLIP/text) — see docs/GPU_SETUP.md.",
            context={"available": sorted(features), "required_any": list(require)},
        )
    return features


def build_video_features(
    media_reference: str,
    *,
    claim_text: Optional[str] = None,
    frames: int = 16,
) -> Dict[str, Any]:
    """Assemble the video-verifier feature dict (frame embeddings + claim text).

    Raises :class:`ModelNotReadyError` when the frame encoder is unavailable or
    the video cannot be decoded.
    """

    encoder = VideoEncoder(_image_encoder(), default_frames=max(1, int(frames)))
    try:
        encoded = encoder.encode_video(media_reference)
    except DependencyError as exc:
        raise ModelNotReadyError(
            f"Video frame encoder unavailable: {exc}",
            hint="Install the frame encoder (CLIP + PyAV) and retry.",
            context={"media_reference": str(media_reference)},
        ) from exc
    except Exception as exc:  # noqa: BLE001 - decoding failure
        raise ModelNotReadyError(
            f"Video decoding failed: {exc}",
            context={"media_reference": str(media_reference)},
        ) from exc

    embedding = np.asarray(encoded.get("video_frame_features", []), dtype=np.float32)
    if embedding.ndim == 2:  # (T, D) -> (1, T, D)
        embedding = embedding[None, ...]
    if embedding.size == 0:
        raise ModelNotReadyError(
            "No frames could be decoded from the video reference.",
            context={"media_reference": str(media_reference)},
        )

    features: Dict[str, Any] = {"video_frame_features": embedding}
    text = text_vector([claim_text])
    if text is not None:
        features["text_features"] = text
    features["timestamps"] = np.asarray([encoded.get("timestamps", [])], dtype=np.float32)
    features["attention_mask"] = np.asarray([encoded.get("attention_mask", [])], dtype=np.int64)
    return features


__all__ = [
    "PRIMARY_IMAGE_GROUP",
    "load_image",
    "clip_vector",
    "text_vector",
    "quality_vector",
    "detection_vector",
    "build_image_features",
    "build_video_features",
    "shared_image_encoder",
    "shared_text_encoder",
]
