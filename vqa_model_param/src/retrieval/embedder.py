"""Text + multimodal embedding wrappers with dependency-free fallbacks.

Heavy backends (``sentence-transformers``, CLIP via ``transformers``) are imported
lazily so that the module loads without them. :class:`HashingEmbedder` is a
deterministic, dependency-free embedder used by unit tests and by any runtime
that has not provisioned foundation encoders.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, List, Optional, Sequence

from src.utils.errors import DependencyError
from src.utils.logging_utils import get_logger

_logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_']+")


def _tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text.lower())


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = sum(v * v for v in vec) ** 0.5
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class HashingEmbedder:
    """Deterministic bag-of-hashes embedder requiring only the stdlib.

    Text is hashed feature-wise (signed feature hashing); images are reduced to a
    deterministic pseudo-vector derived from their bytes. Identical inputs always
    yield identical vectors, which keeps tests reproducible.
    """

    def __init__(self, dim: int = 256) -> None:
        if dim <= 0:
            raise ValueError("Embedding dimension must be positive.")
        self.dim = dim
        self.name = "hashing"

    def encode_text(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._encode_text_one(text) for text in texts]

    def encode_images(self, images: Sequence[Any]) -> List[List[float]]:
        return [self._encode_image_one(image) for image in images]

    def _encode_text_one(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for token in _tokenize(text or ""):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:8], "big") % self.dim
            sign = 1.0 if digest[8] & 1 else -1.0
            vec[idx] += sign
        return _l2_normalize(vec)

    def _encode_image_one(self, image: Any) -> List[float]:
        if image is None:
            return [0.0] * self.dim
        if isinstance(image, bytes):
            payload = image
        elif isinstance(image, str):
            try:
                with open(image, "rb") as fh:
                    payload = fh.read()
            except OSError:
                payload = image.encode("utf-8")
        else:
            payload = repr(image).encode("utf-8")
        return self._bytes_to_vector(payload)

    def _bytes_to_vector(self, payload: bytes) -> List[float]:
        needed = self.dim * 4
        seed = payload
        expanded = b""
        while len(expanded) < needed:
            seed = hashlib.sha256(seed).digest()
            expanded += seed
        vec = [
            int.from_bytes(expanded[i * 4 : i * 4 + 4], "big") / 0xFFFFFFFF - 0.5
            for i in range(self.dim)
        ]
        return _l2_normalize(vec)


class SentenceTransformerEmbedder:
    """sentence-transformers text embedder, imported lazily on first use."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", *, device: Optional[str] = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise DependencyError(
                "sentence-transformers is required for SentenceTransformerEmbedder.",
                hint="Install with `pip install sentence-transformers`.",
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    @property
    def dim(self) -> int:
        model = self._ensure_model()
        return int(model.get_sentence_embedding_dimension())

    @property
    def name(self) -> str:
        return f"sentence-transformers:{self.model_name}"

    def encode_text(self, texts: Sequence[str]) -> List[List[float]]:
        model = self._ensure_model()
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def encode_images(self, images: Sequence[Any]) -> List[List[float]]:
        raise DependencyError(
            "SentenceTransformerEmbedder does not embed images.",
            hint="Use a CLIP embedder for multimodal retrieval.",
        )


class CLIPEmbedder:
    """CLIP-style multimodal embedder built on sentence-transformers CLIP models."""

    def __init__(self, model_name: str = "clip-ViT-B-32", *, device: Optional[str] = None) -> None:
        self.model_name = model_name
        self._device = device
        self._model: Any = None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            raise DependencyError(
                "sentence-transformers is required for CLIPEmbedder.",
                hint="Install with `pip install sentence-transformers`.",
            ) from exc
        self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    @property
    def dim(self) -> int:
        return int(self._ensure_model().get_sentence_embedding_dimension())

    @property
    def name(self) -> str:
        return f"clip:{self.model_name}"

    def encode_text(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self._ensure_model().encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]

    def encode_images(self, images: Sequence[Any]) -> List[List[float]]:
        from PIL import Image  # type: ignore  # optional dependency

        payload = []
        for image in images:
            payload.append(image if isinstance(image, Image.Image) else Image.open(image))
        vectors = self._ensure_model().encode(payload, normalize_embeddings=True)
        return [list(map(float, v)) for v in vectors]


def create_text_embedder(
    backend: str = "hashing",
    *,
    model_name: Optional[str] = None,
    dim: int = 256,
    device: Optional[str] = None,
) -> Any:
    """Instantiate a text embedder by name (``hashing`` | ``sentence-transformers``)."""

    backend = (backend or "hashing").lower()
    if backend in {"hashing", "fallback", "test"}:
        return HashingEmbedder(dim=dim)
    if backend in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerEmbedder(model_name or "all-MiniLM-L6-v2", device=device)
    raise DependencyError(
        f"Unknown embedder backend '{backend}'.",
        hint="Supported backends: hashing, sentence-transformers.",
    )


__all__ = [
    "HashingEmbedder",
    "SentenceTransformerEmbedder",
    "CLIPEmbedder",
    "create_text_embedder",
]
