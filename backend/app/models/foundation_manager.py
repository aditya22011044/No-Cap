"""Foundation-model manager.

NO-CAP AI composes several *foundation* models (a vision-language model, an open
vocabulary detector, a promptable segmenter, CLIP/SigLIP and a sentence encoder).
This manager:

* reports which foundation models are *provisioned* in the current environment;
* constructs them **lazily** and only on first use;
* **never downloads** weights unless ``NOCAP_ALLOW_MODEL_DOWNLOAD`` is set;
* returns ``None`` for any unprovisioned provider so the verification graph
  records an explicit limitation instead of fabricating a result.

Foundation weights are expected to already exist in the environment (cluster
module, local cache, or a configured path). Nothing here trains or fine-tunes.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from src.utils.config import load_config
from src.utils.logging_utils import get_logger
from src.verification.agents.features import shared_image_encoder, shared_text_encoder
from src.verification.agents.state import VerificationDeps

_logger = get_logger(__name__)


@dataclass(frozen=True)
class FoundationDescriptor:
    """Static description of one foundation model slot."""

    name: str
    capability: str
    model_id: str
    packages: tuple[str, ...]
    purpose: str


#: Foundation slots in a stable, user-facing order.
FOUNDATION_DESCRIPTORS: tuple[FoundationDescriptor, ...] = (
    FoundationDescriptor(
        name="vlm",
        capability="media_understanding",
        model_id="Qwen/Qwen2.5-VL-3B-Instruct",
        packages=("torch", "transformers"),
        purpose="Vision-language understanding (descriptions, question answering).",
    ),
    FoundationDescriptor(
        name="grounding",
        capability="object_detector",
        model_id="IDEA-Research/grounding-dino-tiny",
        packages=("torch", "transformers"),
        purpose="Open-vocabulary object detection / grounding.",
    ),
    FoundationDescriptor(
        name="segmentation",
        capability="segmenter",
        model_id="facebook/sam2-hiera-tiny",
        packages=("torch",),
        purpose="Promptable segmentation (SAM 2).",
    ),
    FoundationDescriptor(
        name="clip",
        capability="multimodal_encoder",
        model_id="openai/clip-vit-base-patch32",
        packages=("torch", "transformers"),
        purpose="Image-text similarity via CLIP/SigLIP.",
    ),
    FoundationDescriptor(
        name="text_encoder",
        capability="text_encoder",
        model_id="sentence-transformers/all-MiniLM-L6-v2",
        packages=("sentence_transformers",),
        purpose="Sentence embeddings for retrieval.",
    ),
)


def _package_available(package: str) -> bool:
    return importlib.util.find_spec(package) is not None


def _weights_available_locally(model_id: str) -> bool:
    """True when ``model_id``'s config is already present in the local HF cache.

    Probing the cache lets the manager use weights that were provisioned
    out-of-band (e.g. by ``scripts/prepare_foundation_models.py``) without ever
    triggering a download.
    """

    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # pragma: no cover - huggingface_hub is optional here
        return False
    try:
        cached = try_to_load_from_cache(model_id, "config.json")
    except Exception:  # noqa: BLE001 - cache probing must never raise
        return False
    return isinstance(cached, str)


class FoundationManager:
    """Lazy, non-downloading manager for the project's foundation models."""

    def __init__(
        self,
        *,
        allow_download: bool = False,
        root: Optional[str] = None,
        config: Optional[Any] = None,
    ) -> None:
        self.allow_download = bool(allow_download)
        self.root = root
        self._config = config or load_config("models")
        self._cache: Dict[str, Any] = {}
        self._factories: Dict[str, Callable[[FoundationDescriptor], Optional[Any]]] = {
            "vlm": self._build_vlm,
            "grounding": self._build_grounding,
            "segmentation": self._build_segmentation,
            "clip": self._build_clip,
            "text_encoder": self._build_text_encoder,
        }

    # ------------------------------------------------------------------ #
    # Configuration helpers
    # ------------------------------------------------------------------ #
    def _slot_config(self, name: str) -> Dict[str, Any]:
        section = self._config.get("foundation_models", {}) or {}
        value = section.get(name, {}) if isinstance(section, dict) else {}
        return value if isinstance(value, dict) else {}

    def _allows_load(self, name: str) -> bool:
        slot = self._slot_config(name)
        if self.allow_download or bool(slot.get("allow_download", False)) or bool(slot.get("local_path")):
            return True
        # Encoders are constructed with ``local_files_only``; allow the attempt
        # when their weights already exist in the local HF cache (never downloads).
        descriptor = next((d for d in FOUNDATION_DESCRIPTORS if d.name == name), None)
        if name in self._factories and descriptor is not None:
            return _weights_available_locally(str(slot.get("id") or descriptor.model_id))
        return False

    # ------------------------------------------------------------------ #
    # Availability
    # ------------------------------------------------------------------ #
    def availability(self) -> List[Dict[str, Any]]:
        """Report each foundation slot's dependency + provisioning status."""

        records: List[Dict[str, Any]] = []
        for descriptor in FOUNDATION_DESCRIPTORS:
            missing = [pkg for pkg in descriptor.packages if not _package_available(pkg)]
            slot = self._slot_config(descriptor.name)
            allows = self._allows_load(descriptor.name)
            provisioned = not missing and (allows or self._cache.get(descriptor.name) is not None)
            reasons: List[str] = []
            if missing:
                reasons.append(f"missing packages: {', '.join(missing)}")
            if not allows:
                reasons.append("weights not provisioned (downloads disabled)")
            records.append(
                {
                    "name": descriptor.name,
                    "capability": descriptor.capability,
                    "model_id": str(slot.get("id", descriptor.model_id)),
                    "purpose": descriptor.purpose,
                    "available": bool(provisioned),
                    "loaded": descriptor.name in self._cache,
                    "missing_dependencies": missing,
                    "detail": "; ".join(reasons) or None,
                }
            )
        return records

    # ------------------------------------------------------------------ #
    # Lazy construction
    # ------------------------------------------------------------------ #
    def provider(self, name: str) -> Optional[Any]:
        """Return the constructed provider for ``name`` or ``None``.

        Construction is attempted at most once per process; any failure degrades
        to ``None`` (the graph then records a limitation).
        """

        if name in self._cache:
            return self._cache[name]
        factory = self._factories.get(name)
        descriptor = next((d for d in FOUNDATION_DESCRIPTORS if d.name == name), None)
        if factory is None or descriptor is None:
            self._cache[name] = None
            return None
        if not self._allows_load(name):
            self._cache[name] = None
            return None
        try:
            provider = factory(descriptor)
        except Exception as exc:  # noqa: BLE001 - foundation loading must degrade, never crash
            _logger.warning("Foundation provider '%s' failed to load: %s", name, exc)
            provider = None
        self._cache[name] = provider
        return provider

    def deps(self, *, extra: Optional[VerificationDeps] = None) -> VerificationDeps:
        """Assemble :class:`VerificationDeps` from the available foundation models.

        ``extra`` provides already-loaded custom-model capabilities and is merged
        in (custom models take precedence over foundation adapters).
        """

        deps = extra or VerificationDeps()
        for descriptor in FOUNDATION_DESCRIPTORS:
            if getattr(deps, descriptor.capability, None) is not None:
                continue
            provider = self.provider(descriptor.name)
            if provider is not None:
                setattr(deps, descriptor.capability, provider)
        return deps

    # ------------------------------------------------------------------ #
    # Factories (guarded, no downloads unless explicitly allowed)
    # ------------------------------------------------------------------ #
    def _slot_allow_download(self, name: str) -> bool:
        slot = self._slot_config(name)
        return bool(self.allow_download or slot.get("allow_download", False))

    def _build_vlm(self, descriptor: FoundationDescriptor) -> Optional[Any]:
        if not (_package_available("torch") and _package_available("transformers")):
            return None
        from src.ml.foundation import QwenVLService

        slot = self._slot_config("vlm")
        return QwenVLService(
            str(slot.get("id") or descriptor.model_id),
            revision=slot.get("revision"),
            device=str(slot.get("device", "auto")),
            dtype=str(slot.get("dtype", "auto")),
            max_new_tokens=int(slot.get("max_new_tokens", 512)),
            allow_download=self._slot_allow_download("vlm"),
        )

    def _build_grounding(self, descriptor: FoundationDescriptor) -> Optional[Any]:
        if not (_package_available("torch") and _package_available("transformers")):
            return None
        from src.ml.foundation import GroundingDinoDetector

        slot = self._slot_config("grounding")
        return GroundingDinoDetector(
            str(slot.get("id") or descriptor.model_id),
            revision=slot.get("revision"),
            device=str(slot.get("device", "auto")),
            box_threshold=float(slot.get("box_threshold", 0.30)),
            text_threshold=float(slot.get("text_threshold", 0.25)),
            max_boxes=int(slot.get("max_boxes", 20)),
            allow_download=self._slot_allow_download("grounding"),
        )

    def _build_segmentation(self, descriptor: FoundationDescriptor) -> Optional[Any]:
        if not _package_available("torch"):
            return None
        from src.ml.foundation import Sam2Segmenter

        slot = self._slot_config("segmentation")
        return Sam2Segmenter(
            str(slot.get("id") or descriptor.model_id),
            revision=slot.get("revision"),
            device=str(slot.get("device", "auto")),
            max_masks=int(slot.get("max_masks", 20)),
            allow_download=self._slot_allow_download("segmentation"),
        )

    def _build_clip(self, descriptor: FoundationDescriptor) -> Optional[Any]:
        if not (_package_available("torch") and _package_available("transformers")):
            return None
        # Share the process-wide CLIP image encoder used to assemble features, so
        # the encoder is loaded at most once (and only when something uses it).
        return shared_image_encoder()

    def _build_text_encoder(self, descriptor: FoundationDescriptor) -> Optional[Any]:
        if not _package_available("sentence_transformers"):
            return None
        # Share the process-wide sentence encoder used to assemble features.
        return shared_text_encoder()


def build_manager(*, root: Optional[str] = None) -> FoundationManager:
    """Construct a :class:`FoundationManager` honouring the download environment flag."""

    allow = os.environ.get("NOCAP_ALLOW_MODEL_DOWNLOAD", "0") in {"1", "true", "True"}
    return FoundationManager(allow_download=allow, root=root)


__all__ = [
    "FoundationDescriptor",
    "FOUNDATION_DESCRIPTORS",
    "FoundationManager",
    "build_manager",
]
