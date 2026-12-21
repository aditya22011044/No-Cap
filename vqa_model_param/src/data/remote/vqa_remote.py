"""Concrete remote accessor for the VQA v2 Kaggle dataset.

VQA is distributed as monolithic JSON archives on Kaggle, so strict streaming is
impossible. Media is resolved through the COCO 2017 provider (its ``media_provider``)
so that no duplicate image copy is downloaded.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Optional

from src.data.remote.base import AccessMode, RemoteDatasetAccess, RemoteDatasetSpec
from src.data.remote.kaggle_catalog import KaggleCatalog
from src.data.remote.remote_file_resolver import RemoteFileResolver
from src.utils.errors import DatasetAccessError, DependencyError

__all__ = ["VQA_DATASET_ID", "VqaRemoteAccess", "build_vqa_access"]

VQA_DATASET_ID = "mnhlfuch/vqa-v2"

_ANNOTATION_FILES = {
    "questions_train": "Questions/v2_OpenEnded_mscoco_train2014_questions.json",
    "questions_val": "Questions/v2_OpenEnded_mscoco_val2014_questions.json",
    "annotations_train": "Annotations/v2_mscoco_train2014_annotations.json",
    "annotations_val": "Annotations/v2_mscoco_val2014_annotations.json",
}


class VqaRemoteAccess(RemoteDatasetAccess):
    """Remote accessor for VQA v2 (questions + annotations; images via COCO)."""

    def __init__(
        self,
        spec: Optional[RemoteDatasetSpec] = None,
        *,
        catalog: Optional[KaggleCatalog] = None,
        media_provider: str = "coco2017",
    ) -> None:
        super().__init__(
            spec
            or RemoteDatasetSpec(
                dataset_id=VQA_DATASET_ID,
                source="kaggle",
                access=AccessMode.STRICT_STREAMING,
                media_provider=media_provider,
                annotation_files=dict(_ANNOTATION_FILES),
                license="CC BY 4.0",
                provenance="Kaggle dataset mnhlfuch/vqa-v2",
            )
        )
        self._catalog = catalog or KaggleCatalog()
        self._resolver = RemoteFileResolver(self._catalog, self.spec.dataset_id)
        self._files: list[str] = []

    # ---- Lifecycle ---------------------------------------------------------
    def connect(self) -> bool:
        try:
            import kagglehub  # type: ignore import-not-found  # noqa: F401
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "kagglehub is required to access VQA v2 remotely.",
                hint="Install it with `pip install 'kagglehub[pandas-datasets]>=0.3'`.",
            ) from exc
        self._files = self.list_files()
        self._connected = True
        return True

    def list_files(self) -> list[str]:
        if not self._files:
            self._files = self._resolver.list_files()
        return self._files

    def resolve_file(self, name: str) -> str:
        return self._resolver.resolve(name)

    # ---- Streaming (fails loudly) -----------------------------------------
    def stream_records(self, name: str) -> Iterator[dict[str, Any]]:
        self.fail_streaming_unsupported(
            file_name=name,
            reason=(
                "VQA v2 is published on Kaggle as monolithic JSON archives; individual "
                "questions/annotations cannot be fetched without extracting the archive."
            ),
            suggestions=[
                "Mount a pre-extracted VQA copy (access_mode=existing_mount).",
                "Bounded-cache just the questions/annotations JSON you need, then evict.",
                "Use a mirror that serves the JSON files with HTTP Range support.",
            ],
        )
        return iter(())  # pragma: no cover

    def stream_media(self, record: dict[str, Any]) -> Iterator[bytes]:
        """Delegate image bytes to the COCO provider - never a duplicate copy."""

        self.fail_streaming_unsupported(
            file_name=str(record.get("image_id") or record.get("file_name") or "<image>"),
            reason=(
                "VQA images belong to COCO 2017 and are not re-distributed here; "
                "resolve them through the COCO media provider."
            ),
            suggestions=[
                "Resolve images via the COCO 2017 provider (media_provider=coco2017).",
                "Point the loader at a pre-extracted COCO image directory or mount.",
            ],
        )
        return iter(())  # pragma: no cover

    # ---- Media provider ----------------------------------------------------
    def resolve_media(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return a media reference that points at the COCO provider."""

        image_id = record.get("image_id")
        if image_id is None:
            raise DatasetAccessError(
                "VQA record has no image_id to resolve.",
                hint="Ensure the question/annotation carries an image_id.",
                context={"record_keys": sorted(record.keys())},
            )
        return {
            "media_provider": self.spec.media_provider or "coco2017",
            "image_id": str(image_id),
            "media_type": "image",
            "access_mode": self.spec.access.value,
        }

    def capability_report(self) -> dict[str, Any]:
        return {
            "dataset_id": self.spec.dataset_id,
            "source": self.spec.source,
            "access_mode": self.spec.access.value,
            "connected": self._connected,
            "supports_record_streaming": False,
            "supports_media_streaming": False,
            "requires_download": True,
            "media_provider": self.spec.media_provider,
            "annotation_files": dict(self.spec.annotation_files),
            "num_remote_files": len(self._files),
            "notes": [
                "VQA v2 is distributed as JSON archives; streaming is unsupported.",
                "Images are resolved through the COCO provider to avoid duplication.",
            ],
        }


def build_vqa_access(
    config: Any = None, *, catalog: Optional[KaggleCatalog] = None
) -> VqaRemoteAccess:
    """Build a :class:`VqaRemoteAccess` optionally using ``configs/datasets.yaml``."""

    dataset_id = VQA_DATASET_ID
    media_provider = "coco2017"
    if config is not None and hasattr(config, "get"):
        configured = config.get("datasets.vqa_v2.dataset_id")
        if configured and configured != dataset_id:
            raise DatasetAccessError(
                f"Configured VQA dataset_id {configured!r} does not match expected {dataset_id!r}.",
                hint="Update configs/datasets.yaml or the expected constant.",
            )
        media_provider = config.get("datasets.vqa_v2.media_provider", media_provider) or media_provider
    return VqaRemoteAccess(catalog=catalog, media_provider=media_provider)
