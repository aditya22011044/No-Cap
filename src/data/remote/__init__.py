"""Remote dataset access: streaming-first Kaggle accessors and helpers.

Public surface re-exported for convenience. Heavy dependencies (kagglehub, ijson,
PIL, cv2, ...) are imported lazily inside functions, so importing this package
never requires them.
"""

from __future__ import annotations

from src.data.remote.annotation_reader import AnnotationReader
from src.data.remote.base import AccessMode, RemoteDatasetAccess, RemoteDatasetSpec
from src.data.remote.bounded_cache import BoundedCache
from src.data.remote.coco_remote import COCO_DATASET_ID, CocoRemoteAccess, build_coco_access
from src.data.remote.connectivity import ConnectivityChecker, connectivity_report
from src.data.remote.credentials import (
    KaggleCredentials,
    credential_source,
    has_credentials,
    mask_secret,
    resolve_credentials,
)
from src.data.remote.gqa_remote import GQA_DATASET_ID, GqaRemoteAccess, build_gqa_access
from src.data.remote.kaggle_catalog import KaggleCatalog, dataset_files, dataset_metadata
from src.data.remote.remote_file_resolver import RemoteFileResolver
from src.data.remote.remote_media_loader import RemoteMediaLoader
from src.data.remote.retry_policy import FailureTracker, ResumableState, RetryPolicy, with_retry
from src.data.remote.storage_monitor import StorageMonitor
from src.data.remote.streaming_reader import StreamingReader, open_range, supports_range
from src.data.remote.vqa_remote import VQA_DATASET_ID, VqaRemoteAccess, build_vqa_access

__all__ = [
    "AccessMode",
    "RemoteDatasetSpec",
    "RemoteDatasetAccess",
    "KaggleCatalog",
    "dataset_files",
    "dataset_metadata",
    "RemoteFileResolver",
    "StreamingReader",
    "supports_range",
    "open_range",
    "RemoteMediaLoader",
    "AnnotationReader",
    "BoundedCache",
    "RetryPolicy",
    "with_retry",
    "FailureTracker",
    "ResumableState",
    "ConnectivityChecker",
    "connectivity_report",
    "KaggleCredentials",
    "resolve_credentials",
    "has_credentials",
    "credential_source",
    "mask_secret",
    "StorageMonitor",
    "CocoRemoteAccess",
    "build_coco_access",
    "COCO_DATASET_ID",
    "VqaRemoteAccess",
    "build_vqa_access",
    "VQA_DATASET_ID",
    "GqaRemoteAccess",
    "build_gqa_access",
    "GQA_DATASET_ID",
]
