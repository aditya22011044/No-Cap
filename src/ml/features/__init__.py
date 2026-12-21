"""Feature extraction subsystem.

Public API: the :class:`~src.ml.features.feature_schema.FeatureSchema` contract
plus the lazy encoder wrappers, feature extractors and the sharded
:class:`~src.ml.features.feature_cache.FeatureCache`.
"""

from __future__ import annotations

from src.ml.features.feature_cache import CACHE_VERSION, FeatureCache, FeatureCacheManifest
from src.ml.features.feature_schema import DEFAULT_DIMENSIONS, FEATURE_GROUPS, FeatureSchema
from src.ml.features.grounding_features import GroundingFeatureExtractor, grounding_feature_names
from src.ml.features.image_encoder import ImageEncoder, l2_normalize, resolve_device
from src.ml.features.quality_features import QUALITY_FEATURE_NAMES, QualityFeatureExtractor
from src.ml.features.region_encoder import RegionTextEncoder
from src.ml.features.text_encoder import TextEncoder
from src.ml.features.video_encoder import VideoEncoder

__all__ = [
    "FeatureSchema",
    "FEATURE_GROUPS",
    "DEFAULT_DIMENSIONS",
    "ImageEncoder",
    "TextEncoder",
    "RegionTextEncoder",
    "VideoEncoder",
    "GroundingFeatureExtractor",
    "QualityFeatureExtractor",
    "QUALITY_FEATURE_NAMES",
    "grounding_feature_names",
    "FeatureCache",
    "FeatureCacheManifest",
    "CACHE_VERSION",
    "resolve_device",
    "l2_normalize",
]
