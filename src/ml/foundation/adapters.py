"""Concrete foundation-model adapters.

The verification graph never touches ``torch``/``transformers`` directly; it calls
small capability interfaces (``detect`` / ``segment`` / ``describe``). This module
implements those interfaces on top of the real foundation weights:

* :class:`GroundingDinoDetector` - open-vocabulary detection (Grounding DINO) via
  ``AutoModelForZeroShotObjectDetection``;
* :class:`Sam2Segmenter` - promptable segmentation (SAM 2) via ``Sam2Model`` (with
  a graceful, explicit failure when the installed ``transformers`` lacks SAM 2);
* :class:`QwenVLService` - vision-language understanding (Qwen2.5-VL) for media
  descriptions and (optional) structured claim extraction.

All weights are loaded lazily and offline unless ``allow_download`` is set. No
adapter ever fabricates a box, mask or caption: when a backend or weight is
missing it raises :class:`~src.utils.errors.ModelNotReadyError` so the graph can
record an explicit limitation instead.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, List, Optional, Sequence

from src.ml.features.image_encoder import resolve_device
from src.utils.errors import DependencyError, ModelNotReadyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# Media loading helpers
# --------------------------------------------------------------------------- #
def load_image(media_reference: Any, *, media_type: str = "image") -> Any:
    """Coerce ``media_reference`` into an RGB ``PIL.Image``.

    Accepts a local path, a ``file://``/``http(s)://`` URL, raw ``bytes``, a numpy
    array or an already-open ``PIL.Image``. For videos a single representative
    frame is decoded (best effort) when ``av`` is available.
    """

    from PIL import Image

    if isinstance(media_reference, Image.Image):
        return media_reference.convert("RGB")
    if isinstance(media_reference, (bytes, bytearray)):
        return Image.open(io.BytesIO(bytes(media_reference))).convert("RGB")

    ref = str(media_reference)
    lowered = ref.lower()
    if media_type == "video" or lowered.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm")):
        frame = _decode_middle_frame(media_reference)
        if frame is not None:
            return frame

    if lowered.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(ref, timeout=60) as response:  # noqa: S310 - user-provided media URL
            data = response.read()
        return Image.open(io.BytesIO(data)).convert("RGB")

    path = ref[7:] if lowered.startswith("file://") else ref
    return Image.open(path).convert("RGB")


def _decode_middle_frame(media_reference: Any) -> Optional[Any]:
    """Decode a single representative frame from a video (best effort)."""

    try:
        import av

        with av.open(str(media_reference)) as container:
            stream = container.streams.video[0]
            total = int(stream.frames or 0)
            target = max(0, total // 2)
            for index, frame in enumerate(container.decode(stream)):
                if index >= target:
                    return frame.to_image().convert("RGB")
            # Fallback: rewind and take the first decodable frame.
            container.seek(0)
            for frame in container.decode(stream):
                return frame.to_image().convert("RGB")
    except Exception as exc:  # noqa: BLE001 - video decoding is optional
        _logger.debug("Could not decode a video frame from %s: %s", media_reference, exc)
    return None


def mask_to_png_data_uri(mask: Any) -> Optional[str]:
    """Encode a boolean/uint8 mask as an inline PNG ``data:`` URI (or ``None``)."""

    try:
        import numpy as np
        from PIL import Image

        array = np.asarray(mask)
        if array.ndim == 3:
            array = array[0]
        binary = (array > 0).astype("uint8") * 255
        buffer = io.BytesIO()
        Image.fromarray(binary, mode="L").save(buffer, format="PNG")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    except Exception as exc:  # noqa: BLE001 - mask encoding is best effort
        _logger.debug("Could not encode a mask to PNG: %s", exc)
        return None


def _load_kwargs(*, revision: Optional[str], allow_download: bool) -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if revision:
        kwargs["revision"] = revision
    if not allow_download:
        kwargs["local_files_only"] = True
    return kwargs


def _resolve_dtype(dtype: str, device: str) -> Any:
    import torch

    if dtype in (None, "auto"):
        return torch.float16 if device.startswith("cuda") else torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    return mapping.get(str(dtype).lower(), torch.float32)


def _checkpoint_bytes(model_id: str, *, revision: Optional[str] = None) -> Optional[int]:
    """Best-effort total size (bytes) of a model's cached weight shards.

    Returns ``None`` when the checkpoint is not present in the local HF cache or
    its size cannot be determined. Used only as a *guard*; it never downloads.
    """

    try:
        from huggingface_hub import snapshot_download
    except Exception:  # pragma: no cover - huggingface_hub is optional here
        return None
    try:
        path = snapshot_download(
            repo_id=model_id,
            revision=revision,
            local_files_only=True,
            allow_patterns=["*.safetensors", "*.bin"],
        )
    except Exception:  # noqa: BLE001 - cache probing must never raise
        return None
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            if name.endswith((".safetensors", ".bin")):
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:  # pragma: no cover - transient filesystem error
                    continue
    return total or None


def _available_ram_bytes() -> Optional[int]:
    """Available physical RAM in bytes (``None`` when it cannot be determined)."""

    try:
        import psutil
    except Exception:  # pragma: no cover - psutil is a declared dependency
        return None
    try:
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001 - the guard is best effort
        return None


# --------------------------------------------------------------------------- #
# Grounding DINO — open-vocabulary detection
# --------------------------------------------------------------------------- #
class GroundingDinoDetector:
    """Open-vocabulary object detector backed by Grounding DINO."""

    def __init__(
        self,
        model_id: str = "IDEA-Research/grounding-dino-tiny",
        *,
        revision: Optional[str] = None,
        device: str = "auto",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        max_boxes: int = 20,
        allow_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.box_threshold = float(box_threshold)
        self.text_threshold = float(text_threshold)
        self.max_boxes = int(max_boxes)
        self.allow_download = bool(allow_download)
        self._model: Any = None
        self._processor: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "GroundingDinoDetector":
        if self._model is not None:
            return self
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "transformers/torch are required for grounding.",
                hint="Install transformers>=4.35 and a cluster-provided torch build.",
            ) from exc

        kwargs = _load_kwargs(revision=self.revision, allow_download=self.allow_download)
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)
            model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Grounding model '{self.model_id}' is unavailable offline.",
                hint="Provision the weights (scripts/prepare_foundation_models.py --allow-download).",
                context={"model_id": self.model_id},
            ) from exc
        self._model = model.to(self.device).eval()
        return self

    @staticmethod
    def _prompt(labels: Sequence[str]) -> str:
        cleaned = [str(label).strip().lower() for label in labels if str(label).strip()]
        if not cleaned:
            cleaned = ["object"]
        return ". ".join(cleaned) + "."

    def detect(
        self,
        media_reference: Any,
        queries: Optional[Sequence[str]] = None,
        *,
        labels: Optional[Sequence[str]] = None,
        box_threshold: Optional[float] = None,
        text_threshold: Optional[float] = None,
        max_boxes: Optional[int] = None,
        media_type: str = "image",
        **_: Any,
    ) -> List[Dict[str, Any]]:
        """Detect objects matching ``labels``/``queries``; returns xyxy boxes."""

        import torch

        label_list = [str(x) for x in (labels if labels is not None else queries or [])]
        bt = self.box_threshold if box_threshold is None else float(box_threshold)
        tt = self.text_threshold if text_threshold is None else float(text_threshold)
        limit = self.max_boxes if max_boxes is None else int(max_boxes)

        self.load()
        image = load_image(media_reference, media_type=media_type)
        text = self._prompt(label_list)
        inputs = self._processor(images=image, text=text, return_tensors="pt")
        inputs = {
            key: (value.to(self.device) if hasattr(value, "to") else value)
            for key, value in inputs.items()
        }
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = [image.size[::-1]]  # (height, width)
        try:
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                box_threshold=bt,
                text_threshold=tt,
                target_sizes=target_sizes,
            )
        except TypeError:
            # Older/newer transformers variants use different kwarg names.
            results = self._processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=bt,
                text_threshold=tt,
                target_sizes=target_sizes,
            )

        detections: List[Dict[str, Any]] = []
        for result in results or []:
            boxes = result.get("boxes")
            scores = result.get("scores")
            # transformers >=4.51 returns integer class ids under ``labels`` and the
            # original prompt strings under ``text_labels``; prefer the latter.
            result_labels = result.get("text_labels")
            if result_labels is None:
                result_labels = result.get("labels")
            if boxes is None or scores is None:
                continue
            for index in range(len(scores)):
                box = [float(v) for v in boxes[index].tolist()]
                label = None
                if result_labels is not None and index < len(result_labels):
                    label = str(result_labels[index])
                detections.append(
                    {
                        "label": label,
                        "score": float(scores[index]),
                        "box": box,
                    }
                )
        detections.sort(key=lambda item: item["score"], reverse=True)
        return detections[:limit]

    def describe(self) -> Dict[str, Any]:
        return {
            "adapter": "grounding",
            "model_id": self.model_id,
            "device": self.device,
            "box_threshold": self.box_threshold,
            "text_threshold": self.text_threshold,
        }


# --------------------------------------------------------------------------- #
# SAM 2 — promptable segmentation
# --------------------------------------------------------------------------- #
class Sam2Segmenter:
    """Promptable segmenter backed by SAM 2 (box-prompted)."""

    def __init__(
        self,
        model_id: str = "facebook/sam2-hiera-tiny",
        *,
        revision: Optional[str] = None,
        device: str = "auto",
        max_masks: int = 20,
        allow_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.max_masks = int(max_masks)
        self.allow_download = bool(allow_download)
        self._model: Any = None
        self._processor: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "Sam2Segmenter":
        if self._model is not None:
            return self
        try:
            import torch  # noqa: F401
            from transformers import Sam2Model, Sam2Processor
        except Exception as exc:
            raise ModelNotReadyError(
                "SAM 2 is unavailable: the installed transformers exposes no Sam2Model.",
                hint=(
                    "Upgrade transformers to a build with SAM 2 support "
                    "(pip install -U 'transformers>=4.56') or install facebook's sam2 package."
                ),
                context={"model_id": self.model_id},
            ) from exc

        kwargs = _load_kwargs(revision=self.revision, allow_download=self.allow_download)
        try:
            self._processor = Sam2Processor.from_pretrained(self.model_id, **kwargs)
            model = Sam2Model.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:
            raise ModelNotReadyError(
                f"Segmentation model '{self.model_id}' is unavailable offline.",
                hint="Provision the weights (scripts/prepare_foundation_models.py --allow-download).",
                context={"model_id": self.model_id},
            ) from exc
        self._model = model.to(self.device).eval()
        return self

    def segment(
        self,
        media_reference: Any,
        prompts: Optional[Sequence[Any]] = None,
        *,
        boxes: Optional[Sequence[Sequence[float]]] = None,
        max_masks: Optional[int] = None,
        media_type: str = "image",
        **_: Any,
    ) -> List[Dict[str, Any]]:
        """Segment regions for the supplied boxes; returns mask + box records."""

        import torch

        box_list = [list(map(float, box)) for box in (boxes or prompts or []) if len(list(box)) == 4]
        if not box_list:
            # SAM needs a prompt; without one we return nothing rather than guess.
            return []
        limit = self.max_masks if max_masks is None else int(max_masks)

        self.load()
        image = load_image(media_reference, media_type=media_type)
        inputs = self._processor(images=image, input_boxes=[box_list], return_tensors="pt")
        inputs = {
            key: (value.to(self.device) if hasattr(value, "to") else value)
            for key, value in inputs.items()
        }
        with torch.no_grad():
            outputs = self._model(**inputs)

        # ``Sam2Processor.post_process_masks`` takes only ``(masks, original_sizes)``
        # followed by an optional ``mask_threshold``; the reshaped input sizes are
        # *not* part of its signature (passing them would bind to ``mask_threshold``).
        masks = self._processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            mask_threshold=0.0,
        )
        iou_scores = getattr(outputs, "iou_scores", None)

        records: List[Dict[str, Any]] = []
        batch = masks[0] if masks else None
        for index, box in enumerate(box_list[:limit]):
            score = None
            if iou_scores is not None and index < iou_scores.shape[1]:
                score = float(iou_scores[0, index].max())
            mask_reference = None
            if batch is not None and index < batch.shape[0]:
                mask_reference = mask_to_png_data_uri(batch[index])
            records.append(
                {
                    "box": box,
                    "score": score,
                    "mask_reference": mask_reference,
                }
            )
        return records

    def describe(self) -> Dict[str, Any]:
        return {"adapter": "segmentation", "model_id": self.model_id, "device": self.device}


# --------------------------------------------------------------------------- #
# Qwen2.5-VL — media understanding
# --------------------------------------------------------------------------- #
_DESCRIBE_PROMPT = (
    "Describe the image precisely and factually. Mention the objects present, "
    "their colours, counts, spatial relationships and any text. Do not speculate; "
    "describe only what is visible."
)

_CLAIMS_PROMPT = (
    "Extract the atomic factual claims from the following text as a JSON object "
    'with a single key "claims" mapping to a list. Each claim must be '
    '{"text": ..., "claim_type": <one of OBJECT, ATTRIBUTE, COUNT, SPATIAL, '
    'RELATIONSHIP, ACTION, TEMPORAL, TEXT, GENERAL_SEMANTIC>, "target_object": ..., '
    '"target_attribute": ..., "target_count": ...}. '
    "Return ONLY the JSON. Text:\n\n{text}"
)


class QwenVLService:
    """Vision-language service backed by Qwen2.5-VL for describe/extract."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        *,
        revision: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        max_new_tokens: int = 512,
        allow_download: bool = False,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.dtype = dtype
        self.max_new_tokens = int(max_new_tokens)
        self.allow_download = bool(allow_download)
        self._model: Any = None
        self._processor: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _guard_cpu_memory(self) -> None:
        """Refuse to load on CPU when the weights cannot fit in available RAM.

        Loading a checkpoint far larger than physical RAM can abort the
        interpreter with a *native* out-of-memory fault (an access violation)
        that no ``try``/``except`` can catch, killing the whole backend process.
        Detecting the shortfall up front lets the graph record an explicit
        limitation (degraded mode) instead of crashing.
        """

        required = _checkpoint_bytes(self.model_id, revision=self.revision)
        available = _available_ram_bytes()
        if not required or not available:
            return
        # Weights plus modest headroom for activations / KV cache.
        if required * 1.2 > available:
            raise ModelNotReadyError(
                f"VLM '{self.model_id}' needs ~{required / 1e9:.1f} GB RAM but only "
                f"{available / 1e9:.1f} GB is available; refusing to load on CPU.",
                hint="Run the VLM on a GPU host or one with sufficient memory.",
                context={
                    "model_id": self.model_id,
                    "required_bytes": required,
                    "available_bytes": available,
                },
            )

    def load(self) -> "QwenVLService":
        if self._model is not None:
            return self
        try:
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "transformers/torch with Qwen2.5-VL support are required.",
                hint="Install transformers>=4.49 and a cluster-provided torch build.",
            ) from exc

        if self.device == "cpu":
            self._guard_cpu_memory()
        kwargs = _load_kwargs(revision=self.revision, allow_download=self.allow_download)
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id, **kwargs)
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(self.model_id, **kwargs)
        except Exception as exc:
            raise ModelNotReadyError(
                f"VLM '{self.model_id}' is unavailable offline.",
                hint="Provision the weights (scripts/prepare_foundation_models.py --allow-download).",
                context={"model_id": self.model_id},
            ) from exc
        model = model.to(self.device).eval()
        if self.dtype not in (None, "auto", "fp32", "float32"):
            model = model.to(_resolve_dtype(self.dtype, self.device))
        self._model = model
        return self

    def _generate(self, messages: List[Dict[str, Any]], images: Optional[List[Any]]) -> str:
        import torch

        self.load()
        text = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if images:
            inputs = self._processor(text=[text], images=images, return_tensors="pt")
        else:
            inputs = self._processor(text=[text], return_tensors="pt")
        inputs = {
            key: (value.to(self.device) if hasattr(value, "to") else value)
            for key, value in inputs.items()
        }
        with torch.no_grad():
            generated = self._model.generate(**inputs, max_new_tokens=self.max_new_tokens)
        trimmed = generated[:, inputs["input_ids"].shape[1]:]
        return self._processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def describe(
        self,
        media_reference: Any,
        *,
        question: Optional[str] = None,
        media_type: str = "image",
    ) -> Dict[str, Any]:
        """Return a factual description/caption of the media."""

        image = load_image(media_reference, media_type=media_type)
        prompt = question or _DESCRIBE_PROMPT
        messages = [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": prompt}],
            }
        ]
        caption = self._generate(messages, [image])
        return {
            "caption": caption,
            "description": caption,
            "model_id": self.model_id,
            "media_type": media_type,
        }

    def extract_claims(self, text: str, *, question: Optional[str] = None) -> Dict[str, Any]:
        """Extract structured atomic claims as ``{"claims": [...]}``."""

        if not text or not text.strip():
            return {"claims": []}
        prompt = _CLAIMS_PROMPT.format(text=text.strip())
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        raw = self._generate(messages, None)
        return _parse_json_object(raw)

    def describe_adapter(self) -> Dict[str, Any]:
        return {"adapter": "vlm", "model_id": self.model_id, "device": self.device}


def _parse_json_object(raw: str) -> Dict[str, Any]:
    """Best-effort JSON extraction from a VLM reply (never raises)."""

    import json

    if not raw:
        return {"claims": []}
    candidate = raw.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        if candidate.lower().startswith("json"):
            candidate = candidate[4:]
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return {"claims": []}
    try:
        payload = json.loads(candidate[start : end + 1])
    except Exception:  # noqa: BLE001 - VLM output is untrusted
        return {"claims": []}
    return payload if isinstance(payload, dict) else {"claims": payload}


__all__ = [
    "GroundingDinoDetector",
    "Sam2Segmenter",
    "QwenVLService",
    "load_image",
    "mask_to_png_data_uri",
]
