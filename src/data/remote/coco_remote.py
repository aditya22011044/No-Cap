"""Concrete remote accessor for the COCO 2017 Kaggle dataset.

The Kaggle distribution of COCO 2017 is a set of monolithic ZIP archives, so
strict streaming of the images/annotations is not possible. This accessor
therefore: lists the archive files, resolves logical names, and loudly fails
(with concrete guidance) whenever streaming is requested - it never silently
downloads the dataset.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Optional

from src.data.remote.base import AccessMode, RemoteDatasetAccess, RemoteDatasetSpec
from src.data.remote.kaggle_catalog import KaggleCatalog
from src.data.remote.remote_file_resolver import RemoteFileResolver
from src.utils.errors import DatasetAccessError, DependencyError

__all__ = ["COCO_DATASET_ID", "CocoRemoteAccess", "build_coco_access"]

COCO_DATASET_ID = "snikhilrao/coco-2017"

_ANNOTATION_FILES = {
    "instances_train": "annotations/instances_train2017.json",
    "instances_val": "annotations/instances_val2017.json",
    "captions_train": "annotations/captions_train2017.json",
    "captions_val": "annotations/captions_val2017.json",
    "person_keypoints_train": "annotations/person_keypoints_train2017.json",
    "person_keypoints_val": "annotations/person_keypoints_val2017.json",
}


class CocoRemoteAccess(RemoteDatasetAccess):
    """Remote accessor for COCO 2017 (images + instance/caption annotations)."""

    def __init__(
        self,
        spec: Optional[RemoteDatasetSpec] = None,
        *,
        catalog: Optional[KaggleCatalog] = None,
    ) -> None:
        super().__init__(
            spec
            or RemoteDatasetSpec(
                dataset_id=COCO_DATASET_ID,
                source="kaggle",
                access=AccessMode.STRICT_STREAMING,
                annotation_files=dict(_ANNOTATION_FILES),
                license="CC BY 4.0 (annotations) / Flickr terms (images)",
                provenance="Kaggle dataset snikhilrao/coco-2017",
            )
        )
        self._catalog = catalog or KaggleCatalog()
        self._resolver = RemoteFileResolver(self._catalog, self.spec.dataset_id)
        self._files: list[str] = []

    # ---- Lifecycle ---------------------------------------------------------
    def connect(self) -> bool:
        """Verify kagglehub is importable and lazily enumerate the archives."""

        try:
            import kagglehub  # type: ignore import-not-found  # noqa: F401
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "kagglehub is required to access COCO 2017 remotely.",
                hint="Install it with `pip install 'kagglehub[pandas-datasets]>=0.3'`.",
            ) from exc
        self._files = self.list_files()
        self._connected = True
        return True

    def list_files(self) -> list[str]:
        """Return the remote archive paths for COCO 2017."""

        if not self._files:
            self._files = self._resolver.list_files()
        return self._files

    def resolve_file(self, name: str) -> str:
        """Resolve a logical annotation/archive name to a remote path."""

        return self._resolver.resolve(name)

    # ---- Streaming (fails loudly) -----------------------------------------
    def stream_records(self, name: str) -> Iterator[dict[str, Any]]:
        """COCO archives cannot be streamed; raise with concrete guidance."""

        self.fail_streaming_unsupported(
            file_name=name,
            reason=(
                "COCO 2017 is published on Kaggle as monolithic ZIP archives; individual "
                "annotation records cannot be fetched without extracting the archive."
            ),
            suggestions=[
                "Mount a pre-extracted COCO copy (access_mode=existing_mount).",
                "Enable bounded caching to extract only the annotation JSON you need, then evict.",
                "Use a streaming mirror that re-hosts the annotation JSON with HTTP Range support.",
            ],
        )
        return iter(())  # pragma: no cover - unreachable, keeps return type honest

    def stream_media(self, record: dict[str, Any]) -> Iterator[bytes]:
        """Individual COCO images cannot be streamed from the Kaggle archive."""

        self.fail_streaming_unsupported(
            file_name=str(record.get("file_name") or record.get("image_id") or "<image>"),
            reason="Image files live inside the Kaggle ZIP archives and are not individually addressable.",
            suggestions=[
                "Provide pre-extracted images via a local directory or read-only mount.",
                "Serve images through a mirror that supports per-file HTTP Range requests.",
            ],
        )
        return iter(())  # pragma: no cover

    # ---- Capabilities ------------------------------------------------------
    def capability_report(self) -> dict[str, Any]:
        return {
            "dataset_id": self.spec.dataset_id,
            "source": self.spec.source,
            "access_mode": self.spec.access.value,
            "connected": self._connected,
            "supports_record_streaming": False,
            "supports_media_streaming": False,
            "requires_download": True,
            "annotation_files": dict(self.spec.annotation_files),
            "num_remote_files": len(self._files),
            "notes": [
                "Kaggle COCO 2017 is distributed as ZIP archives; streaming is unsupported.",
                "Use an existing mount or bounded caching for actual loads.",
            ],
        }


def build_coco_access(
    config: Any = None, *, catalog: Optional[KaggleCatalog] = None
) -> CocoRemoteAccess:
    """Build a :class:`CocoRemoteAccess` optionally using ``configs/datasets.yaml``."""

    dataset_id = COCO_DATASET_ID
    if config is not None and hasattr(config, "get"):
        configured = config.get("datasets.coco2017.dataset_id")
        if configured and configured != dataset_id:
            raise DatasetAccessError(
                f"Configured COCO dataset_id {configured!r} does not match expected {dataset_id!r}.",
                hint="Update configs/datasets.yaml or the expected constant.",
            )
    return CocoRemoteAccess(catalog=catalog)
