"""Foundation-model adapters for NO-CAP AI.

These thin, dependency-injected wrappers expose the foundation models (a
vision-language model, an open-vocabulary detector and a promptable segmenter)
through the small capability interfaces the verification graph expects:

* :class:`GroundingDinoDetector` -> ``detect(media_reference, labels=..., ...)``
* :class:`Sam2Segmenter`        -> ``segment(media_reference, boxes=..., ...)``
* :class:`QwenVLService`        -> ``describe(...)`` / ``extract_claims(...)``

Every adapter imports ``torch``/``transformers`` lazily so importing this module
never requires the deep-learning stack, never downloads weights unless explicitly
allowed, and degrades to a clear error (never a fabricated result) when its
weights or backend are unavailable.
"""

from __future__ import annotations

from src.ml.foundation.adapters import (
    GroundingDinoDetector,
    QwenVLService,
    Sam2Segmenter,
    load_image,
    mask_to_png_data_uri,
)

__all__ = [
    "GroundingDinoDetector",
    "Sam2Segmenter",
    "QwenVLService",
    "load_image",
    "mask_to_png_data_uri",
]
