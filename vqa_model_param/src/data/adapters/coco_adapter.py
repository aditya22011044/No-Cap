"""Adapter for COCO 2017 (existence, counting, caption, grounding, segmentation).

Polygon/RLE segmentation decoding uses ``pycocotools`` when available (lazy
import); otherwise the raw segmentation structure is preserved. Crucially, the
absence of an annotation is NEVER treated as proof that an object is absent: COCO
instance annotations are not exhaustive, so only positive (supporting) claims are
emitted here.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

from src.data.adapters.base import DatasetAdapter, DiscoveryResult, count_by_extension, iter_paths
from src.data.remote.annotation_reader import AnnotationReader
from src.data.schema import NOCAPBenchRecord
from src.utils.errors import DependencyError, ValidationError
from src.utils.validation import is_image_file

__all__ = ["CocoAdapter"]

_SPLIT_BY_TOKEN = {"train2017": "train", "val2017": "validation", "train2014": "train", "val2014": "validation"}


class CocoAdapter(DatasetAdapter):
    """Normalise local COCO 2017 annotations into claim records."""

    name = "coco2017"

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        super().__init__(root)
        self._reader = AnnotationReader()

    # ---- Paths -------------------------------------------------------------
    def annotation_dir(self) -> Optional[Path]:
        if self._root is None:
            return None
        candidate = self._root / "annotations"
        return candidate if candidate.is_dir() else None

    def _annotation_files(self) -> dict[str, Path]:
        ann_dir = self.annotation_dir()
        if ann_dir is None:
            return {}
        found: dict[str, Path] = {}
        for path in ann_dir.glob("*.json"):
            found[path.stem] = path
        return found

    def media_files(self) -> list[Path]:
        if self._root is None:
            return []
        return [p for p in iter_paths(self._root, ["*.jpg", "*.jpeg", "*.png"]) if is_image_file(str(p))]

    # ---- Discovery ---------------------------------------------------------
    def discover(self) -> DiscoveryResult:
        result = DiscoveryResult(dataset=self.name, available=False, root=self._root)
        if self._root is None or not self._root.exists():
            result.add_note("COCO root not found locally.")
            return result
        ann_files = self._annotation_files()
        media = self.media_files()
        exts = count_by_extension(media)
        result.available = bool(ann_files)
        result.media_files = len(media)
        result.annotation_files = len(ann_files)
        result.formats = sorted(exts)
        result.locally_discovered = len(media)
        result.validated = bool(ann_files and media)
        if ann_files:
            result.add_note(f"Annotation files: {sorted(ann_files)}")
        if not media:
            result.add_note("No local images found; image access may require the remote provider.")
        if media and not ann_files:
            result.add_note("Images present but no COCO annotation JSON found.")
        result.missing_media = 0  # Cannot be known without an explicit id list.
        result.unknown_count = len(media)
        return result

    # ---- Audit -------------------------------------------------------------
    def audit(self) -> dict[str, Any]:
        ann_files = self._annotation_files()
        media = self.media_files()
        return {
            "dataset": self.name,
            "root": str(self._root) if self._root else None,
            "annotation_files": {k: str(v) for k, v in ann_files.items()},
            "num_media": len(media),
            "media_by_extension": count_by_extension(media),
            "note": "Absence of an annotation is not evidence of object absence.",
        }

    def capabilities(self) -> dict[str, Any]:
        return {
            "dataset": self.name,
            "access": "local",
            "media_type": "image",
            "tasks": [
                "object_existence",
                "object_counting",
                "caption_verification",
                "grounding",
                "segmentation",
            ],
            "requires_pycocotools_for_masks": True,
            "supports_negative_claims": False,
            "notes": ["COCO annotations are not exhaustive; only supporting claims are emitted."],
        }

    # ---- Normalisation -----------------------------------------------------
    def normalize(self, max_samples: Optional[int] = None) -> Iterator[NOCAPBenchRecord]:
        ann_files = self._annotation_files()
        if not ann_files:
            return
        produced = 0

        # 1. Captions -> caption verification claims.
        for stem, path in ann_files.items():
            if "captions" not in stem:
                continue
            split = _split_for_token(stem)
            for caption in self._reader.coco_captions(path):
                yield self._caption_record(caption, stem, split)
                produced += 1
                if max_samples is not None and produced >= max_samples:
                    return

        # 2. Instances -> existence / counting / grounding / segmentation.
        for stem, path in ann_files.items():
            if "instances" not in stem:
                continue
            split = _split_for_token(stem)
            categories = {c.get("id"): c.get("name") for c in self._reader.coco_categories(path)}
            image_index = {img.get("id"): img for img in self._reader.coco_images(path)}
            counts: dict[Any, dict[str, int]] = defaultdict(lambda: defaultdict(int))
            for annotation in self._reader.coco_annotations(path):
                image_id = annotation.get("image_id")
                category = categories.get(annotation.get("category_id"), str(annotation.get("category_id")))
                counts[image_id][category] += 1
                yield self._grounding_record(annotation, image_index.get(image_id), stem, split, category)
                produced += 1
                if max_samples is not None and produced >= max_samples:
                    return
            for image_id, category_counts in counts.items():
                for category, count in category_counts.items():
                    yield self._count_record(image_id, category, count, image_index.get(image_id), stem, split)
                    produced += 1
                    if max_samples is not None and produced >= max_samples:
                        return

    # ---- Record builders ---------------------------------------------------
    def _image_reference(self, image: Optional[dict[str, Any]]) -> Optional[str]:
        if not image:
            return None
        file_name = image.get("file_name")
        if not file_name:
            return None
        return file_name

    def _caption_record(self, caption: dict[str, Any], stem: str, split: Optional[str]) -> NOCAPBenchRecord:
        image_id = str(caption.get("image_id"))
        return NOCAPBenchRecord(
            sample_id=f"coco2017:caption:{caption.get('id')}",
            source_dataset=self.name,
            source_version="2017",
            source_record_id=str(caption.get("id")),
            source_split=split,
            media_type="image",
            media_reference=image_id,
            media_access_mode="local",
            image_id=image_id,
            claim_text=caption.get("caption"),
            claim_type="GENERAL_SEMANTIC",
            verdict="SUPPORTED",
            annotation_source=f"coco2017/{stem}",
            annotation_quality="gold",
            validation_status="AUTO",
            is_synthetic=False,
            is_human_validated=False,
            split=split,
        )

    def _grounding_record(
        self,
        annotation: dict[str, Any],
        image: Optional[dict[str, Any]],
        stem: str,
        split: Optional[str],
        category: str,
    ) -> NOCAPBenchRecord:
        bbox = annotation.get("bbox")
        box = None
        if bbox and len(bbox) == 4:
            x, y, w, h = bbox
            box = {"x1": float(x), "y1": float(y), "x2": float(x + w), "y2": float(y + h), "category": category}
        image_id = str(annotation.get("image_id"))
        mask_refs = None
        if annotation.get("segmentation"):
            mask_refs = [f"coco2017:{annotation.get('id')}"]
        return NOCAPBenchRecord(
            sample_id=f"coco2017:ann:{annotation.get('id')}",
            source_dataset=self.name,
            source_version="2017",
            source_record_id=str(annotation.get("id")),
            source_split=split,
            media_type="image",
            media_reference=image_id,
            media_access_mode="local",
            image_id=image_id,
            claim_text=f"The image contains a {category}.",
            claim_type="OBJECT",
            verdict="SUPPORTED",
            target_object=category,
            bounding_boxes=[box] if box else None,
            mask_references=mask_refs,
            annotation_source=f"coco2017/{stem}",
            annotation_quality="gold",
            validation_status="AUTO",
            split=split,
        )

    def _count_record(
        self,
        image_id: Any,
        category: str,
        count: int,
        image: Optional[dict[str, Any]],
        stem: str,
        split: Optional[str],
    ) -> NOCAPBenchRecord:
        return NOCAPBenchRecord(
            sample_id=f"coco2017:count:{image_id}:{category}",
            source_dataset=self.name,
            source_version="2017",
            source_record_id=f"{image_id}:{category}",
            source_split=split,
            media_type="image",
            media_reference=str(image_id),
            media_access_mode="local",
            image_id=str(image_id),
            claim_text=f"There are {count} {category}(s) in the image.",
            claim_type="COUNT",
            verdict="SUPPORTED",
            target_object=category,
            target_count=count,
            annotation_source=f"coco2017/{stem}",
            annotation_quality="gold",
            validation_status="AUTO",
            split=split,
        )

    # ---- Segmentation decoding (optional dependency) -----------------------
    def decode_segmentation(self, annotation: dict[str, Any]) -> Any:
        """Decode a segmentation annotation to RLE using ``pycocotools`` if present."""

        try:
            from pycocotools import mask as mask_utils  # type: ignore import-not-found
        except ImportError as exc:  # pragma: no cover - dependency guard
            raise DependencyError(
                "pycocotools is required to decode COCO RLE/polygon masks.",
                hint="Install it with `pip install pycocotools>=2.0.7`.",
            ) from exc
        segmentation = annotation.get("segmentation")
        if segmentation is None:
            raise ValidationError("Annotation has no segmentation to decode.")
        if isinstance(segmentation, list):
            rles = mask_utils.frPyObjects(segmentation, annotation.get("height", 0), annotation.get("width", 0))
            return mask_utils.merge(rles)
        return mask_utils.decode(segmentation)


def _split_for_token(stem: str) -> Optional[str]:
    for token, split in _SPLIT_BY_TOKEN.items():
        if token in stem:
            return split
    return None
