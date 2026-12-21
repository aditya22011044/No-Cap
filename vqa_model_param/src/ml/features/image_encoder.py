"""CLIP/SigLIP image embedding wrapper.

``transformers`` and ``torch`` are imported lazily inside :meth:`ImageEncoder.load`
so that importing this module never requires the deep-learning stack. Model
weights are resolved by the foundation-model manager; when
``allow_download`` is ``False`` the hub is queried offline only and a clear
:class:`~src.utils.errors.DependencyError` is raised if the weights are absent.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

from src.utils.errors import DependencyError

_IMAGE_KEYS = ("pixel_values", "pixel_values_videos")


def resolve_device(device: str = "auto") -> str:
    """Resolve ``"auto"`` to ``cuda`` when available, else ``cpu``."""

    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch optional
        return "cpu"


def _resolve_dtype(dtype: str, device: str) -> "Any":
    import torch

    if dtype in (None, "auto"):
        return torch.float16 if device.startswith("cuda") else torch.float32
    mapping = {"bf16": torch.bfloat16, "fp16": torch.float16, "float16": torch.float16, "fp32": torch.float32}
    return mapping.get(str(dtype).lower(), torch.float32)


def _to_pil(image: Any) -> Any:
    """Coerce a path / bytes / array / PIL image into an RGB ``PIL.Image``."""

    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")
    if isinstance(image, (bytes, bytearray)):
        import io

        return Image.open(io.BytesIO(bytes(image))).convert("RGB")
    array = np.asarray(image)
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return Image.fromarray(array).convert("RGB")


class ImageEncoder:
    """Lazy wrapper around a CLIP/SigLIP vision encoder."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        *,
        revision: Optional[str] = None,
        device: str = "auto",
        dtype: str = "auto",
        allow_download: bool = False,
        normalize: bool = True,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.dtype = dtype
        self.allow_download = allow_download
        self.normalize = normalize
        self._model: Any = None
        self._processor: Any = None
        self._dim: Optional[int] = None

    # ------------------------------------------------------------------ #
    @property
    def dim(self) -> int:
        if self._dim is None and self._model is not None:
            config = getattr(self._model, "config", None)
            self._dim = int(getattr(config, "projection_dim", 0) or getattr(config, "hidden_size", 0) or 0)
        return int(self._dim or 0)

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> "ImageEncoder":
        """Load the processor and model (idempotent)."""

        if self._model is not None:
            return self
        try:
            import torch  # noqa: F401
            from transformers import AutoModel, AutoProcessor
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "transformers/torch are required for the image encoder.",
                hint="Install transformers>=4.45 and a cluster-provided torch build.",
            ) from exc

        load_kwargs: dict[str, Any] = {}
        if self.revision:
            load_kwargs["revision"] = self.revision
        if not self.allow_download:
            load_kwargs["local_files_only"] = True
        try:
            self._processor = AutoProcessor.from_pretrained(self.model_id, **load_kwargs)
            model = AutoModel.from_pretrained(self.model_id, **load_kwargs)
        except Exception as exc:
            raise DependencyError(
                f"Could not load image encoder '{self.model_id}' offline: {exc}",
                hint="Pre-download the weights or set allow_download=True in the model config.",
            ) from exc

        model = model.to(self.device).eval()
        if self.dtype not in (None, "auto", "fp32", "float32"):
            model = model.to(_resolve_dtype(self.dtype, self.device))
        self._model = model
        _ = self.dim
        return self

    def encode_images(self, images: Sequence[Any]) -> np.ndarray:
        """Encode a batch of images to a ``[N, D]`` float32 array."""

        import torch

        self.load()
        pil_images = [_to_pil(image) for image in images]
        if not pil_images:
            return np.zeros((0, self.dim), dtype=np.float32)
        inputs = self._processor(images=pil_images, return_tensors="pt")
        model_dtype = next((p.dtype for p in self._model.parameters()), None)
        inputs = {
            k: (
                v.to(device=self.device, dtype=model_dtype)
                if (model_dtype is not None and v.is_floating_point())
                else v.to(device=self.device)
            )
            for k, v in inputs.items()
            if k in _IMAGE_KEYS
        }
        with torch.no_grad():
            if hasattr(self._model, "get_image_features"):
                features = self._model.get_image_features(**inputs)
            elif hasattr(self._model, "vision_model"):
                features = self._model.vision_model(**inputs).pooler_output
            else:  # pragma: no cover - defensive
                raise DependencyError(
                    f"Model '{self.model_id}' exposes no image-embedding API.",
                    hint="Use a CLIP/SigLIP-compatible checkpoint.",
                )
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = features.float()
        if self.normalize:
            features = torch.nn.functional.normalize(features, dim=-1)
        self._dim = int(features.shape[-1])
        return features.cpu().numpy().astype(np.float32)

    def encode_image(self, image: Any) -> np.ndarray:
        """Encode a single image to a ``[D]`` float32 vector."""

        return self.encode_images([image])[0]

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts into the joint vision-language space when supported."""

        import torch

        self.load()
        items = [t if t is not None else "" for t in texts]
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        if not hasattr(self._model, "get_text_features"):
            raise DependencyError(
                f"Model '{self.model_id}' does not expose get_text_features.",
                hint="Use a dual-encoder CLIP/SigLIP checkpoint for cross-modal text encoding.",
            )
        inputs = self._processor(text=items, padding=True, truncation=True, return_tensors="pt")
        inputs = {
            k: v.to(self.device)
            for k, v in inputs.items()
            if k in ("input_ids", "attention_mask", "position_ids")
        }
        with torch.no_grad():
            features = self._model.get_text_features(**inputs)
        if hasattr(features, "pooler_output"):
            features = features.pooler_output
        features = features.float()
        if self.normalize:
            features = torch.nn.functional.normalize(features, dim=-1)
        return features.cpu().numpy().astype(np.float32)

    def describe(self) -> dict[str, Any]:
        return {
            "encoder": "image",
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dtype": self.dtype,
            "dim": self.dim,
        }


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows of ``vectors`` (safe against zero rows)."""

    array = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.clip(norms, 1e-12, None)


__all__: List[str] = ["ImageEncoder", "resolve_device", "l2_normalize"]
