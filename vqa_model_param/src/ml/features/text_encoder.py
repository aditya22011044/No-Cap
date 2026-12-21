"""Sentence-transformer text embedding wrapper.

``sentence_transformers`` is imported lazily. When ``allow_download`` is ``False``
the encoder resolves weights from the local cache only and raises a clear
:class:`~src.utils.errors.DependencyError` otherwise.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from src.ml.features.image_encoder import resolve_device
from src.utils.errors import DependencyError


class TextEncoder:
    """Lazy wrapper around a sentence-transformers text encoder."""

    def __init__(
        self,
        model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        revision: Optional[str] = None,
        device: str = "auto",
        allow_download: bool = False,
        normalize: bool = True,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = resolve_device(device)
        self.allow_download = allow_download
        self.normalize = normalize
        self._model: Any = None
        self._dim: Optional[int] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def dim(self) -> int:
        if self._dim is None and self._model is not None:
            try:
                self._dim = int(self._model.get_sentence_embedding_dimension())
            except Exception:  # pragma: no cover - defensive
                self._dim = 0
        return int(self._dim or 0)

    def load(self) -> "TextEncoder":
        """Load the sentence-transformer model (idempotent)."""

        if self._model is not None:
            return self
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "sentence-transformers is required for the text encoder.",
                hint="Install sentence-transformers>=3.0.",
            ) from exc

        kwargs: dict[str, Any] = {}
        if self.revision:
            kwargs["revision"] = self.revision
        if not self.allow_download:
            kwargs["local_files_only"] = True
        try:
            self._model = SentenceTransformer(self.model_id, device=self.device, **kwargs)
        except Exception as exc:
            raise DependencyError(
                f"Could not load text encoder '{self.model_id}' offline: {exc}",
                hint="Pre-download the weights or set allow_download=True in the model config.",
            ) from exc
        _ = self.dim
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode texts to a ``[N, D]`` float32 array."""

        self.load()
        items = [t if t is not None else "" for t in texts]
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        vectors = self._model.encode(
            items,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )
        array = np.asarray(vectors, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        self._dim = int(array.shape[-1])
        return array

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def describe(self) -> dict[str, Any]:
        return {
            "encoder": "text",
            "model_id": self.model_id,
            "revision": self.revision,
            "device": self.device,
            "dim": self.dim,
        }


__all__: List[str] = ["TextEncoder"]
