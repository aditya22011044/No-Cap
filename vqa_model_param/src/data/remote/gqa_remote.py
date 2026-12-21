"""Concrete remote accessor for the GQA questions Kaggle dataset.

GQA is published as monolithic question JSON archives, so strict streaming is
impossible. Images are resolved through the local Visual Genome provider - GQA
images are a Visual Genome subset and MUST NOT be downloaded again.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Optional

from src.data.remote.base import AccessMode, RemoteDatasetAccess, RemoteDatasetSpec
from src.data.remote.kaggle_catalog import KaggleCatalog
from src.data.remote.remote_file_resolver import RemoteFileResolver
from src.utils.errors import DatasetAccessError, DependencyError

__all__ = ["GQA_DATASET_ID", "GqaRemoteAccess", "build_gqa_access"]

GQA_DATASET_ID = "ammarmasselhy/gqa-questions"

_ANNOTATION_FILES = {
    "train_balanced": "train_balanced_questions.json",
    "val_balanced": "val_balanced_questions.json",
    "testdev_balanced": "testdev_balanced_questions.json",
}


class GqaRemoteAccess(RemoteDatasetAccess):
    """Remote accessor for GQA questions (images via Visual Genome)."""

    def __init__(
        self,
        spec: Optional[RemoteDatasetSpec] = None,
        *,
        catalog: Optional[KaggleCatalog] = None,
        media_provider: str = "visual_genome",
    ) -> None:
        super().__init__(
            spec
            or RemoteDatasetSpec(
                dataset_id=GQA_DATASET_ID,
                source="kaggle",
                access=AccessMode.STRICT_STREAMING,
                media_provider=media_provider,
                annotation_files=dict(_ANNOTATION_FILES),
                license="CC BY 4.0 (questions); Visual Genome terms (images)",
                provenance="Kaggle dataset ammarmasselhy/gqa-questions",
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
                "kagglehub is required to access GQA remotely.",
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
                "GQA questions are published on Kaggle as monolithic JSON archives; "
                "individual question records cannot be fetched without extraction."
            ),
            suggestions=[
                "Mount a pre-extracted GQA question JSON directory (access_mode=existing_mount).",
                "Bounded-cache only the question file required, then evict.",
                "Use a mirror serving the JSON files with HTTP Range support.",
            ],
        )
        return iter(())  # pragma: no cover

    def stream_media(self, record: dict[str, Any]) -> Iterator[bytes]:
        """Delegate image bytes to Visual Genome - never a duplicate GQA copy."""

        self.fail_streaming_unsupported(
            file_name=str(record.get("imageId") or record.get("image_id") or "<image>"),
            reason=(
                "GQA images are a Visual Genome subset and are not re-distributed with the "
                "questions; resolving them locally avoids downloading duplicates."
            ),
            suggestions=[
                "Resolve images via the local Visual Genome provider (media_provider=visual_genome).",
                "Do not fetch GQA image archives separately - reuse Visual Genome images.",
            ],
        )
        return iter(())  # pragma: no cover

    # ---- Media provider ----------------------------------------------------
    def resolve_media(self, record: dict[str, Any]) -> dict[str, Any]:
        """Return a media reference pointing at the Visual Genome provider."""

        image_id = record.get("imageId", record.get("image_id"))
        if image_id is None:
            raise DatasetAccessError(
                "GQA record has no imageId to resolve.",
                hint="Ensure the question carries an imageId field.",
                context={"record_keys": sorted(record.keys())},
            )
        return {
            "media_provider": self.spec.media_provider or "visual_genome",
            "image_id": str(image_id),
            "media_type": "image",
            "access_mode": self.spec.access.value,
            "note": "GQA images are a Visual Genome subset; reuse local Visual Genome files.",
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
                "GQA questions are distributed as JSON archives; streaming is unsupported.",
                "Images are resolved through local Visual Genome to avoid duplicate downloads.",
            ],
        }


def build_gqa_access(
    config: Any = None, *, catalog: Optional[KaggleCatalog] = None
) -> GqaRemoteAccess:
    """Build a :class:`GqaRemoteAccess` optionally using ``configs/datasets.yaml``."""

    dataset_id = GQA_DATASET_ID
    media_provider = "visual_genome"
    if config is not None and hasattr(config, "get"):
        configured = config.get("datasets.gqa.dataset_id")
        if configured and configured != dataset_id:
            raise DatasetAccessError(
                f"Configured GQA dataset_id {configured!r} does not match expected {dataset_id!r}.",
                hint="Update configs/datasets.yaml or the expected constant.",
            )
        media_provider = config.get("datasets.gqa.media_provider", media_provider) or media_provider
    return GqaRemoteAccess(catalog=catalog, media_provider=media_provider)
