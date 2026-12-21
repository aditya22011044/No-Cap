"""Format-specific incremental annotation readers.

Each reader returns an iterator of plain dictionaries and never builds a
DataFrame or materialises the whole file. COCO, VQA and GQA layouts are all
supported; the exact key paths used to locate nested arrays are documented on
each method.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any, Optional

from src.data.remote.streaming_reader import StreamingReader

__all__ = [
    "AnnotationReader",
    "iter_coco_images",
    "iter_coco_annotations",
    "iter_coco_captions",
    "iter_vqa_questions",
    "iter_vqa_annotations",
    "iter_vqa_pairs",
    "iter_gqa_questions",
]


class AnnotationReader:
    """Incremental readers for the supported annotation formats."""

    def __init__(self, streamer: Optional[StreamingReader] = None) -> None:
        self._streamer = streamer or StreamingReader()

    # ---- COCO --------------------------------------------------------------
    def coco_images(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield COCO image entries from the ``images`` array."""

        yield from self._streamer.iter_json_array(path, item_path="images")

    def coco_annotations(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield COCO annotation entries (instances/keypoints) from ``annotations``."""

        yield from self._streamer.iter_json_array(path, item_path="annotations")

    def coco_captions(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield COCO caption entries from the captions file's ``annotations`` array."""

        yield from self._streamer.iter_json_array(path, item_path="annotations")

    def coco_categories(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield COCO category entries from the ``categories`` array."""

        yield from self._streamer.iter_json_array(path, item_path="categories")

    # ---- VQA ---------------------------------------------------------------
    def vqa_questions(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield VQA questions from the ``questions`` array."""

        yield from self._streamer.iter_json_array(path, item_path="questions")

    def vqa_annotations(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield VQA annotations from the ``annotations`` array."""

        yield from self._streamer.iter_json_array(path, item_path="annotations")

    def vqa_pairs(
        self,
        questions_path: str | os.PathLike[str],
        annotations_path: str | os.PathLike[str],
        *,
        max_samples: Optional[int] = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield ``{question, annotation}`` pairs matched on ``question_id``.

        The questions are indexed in memory (they are the smaller side); the
        annotations file is streamed.
        """

        question_index: dict[Any, dict[str, Any]] = {
            q.get("question_id"): q for q in self.vqa_questions(questions_path)
        }
        yielded = 0
        for annotation in self.vqa_annotations(annotations_path):
            question = question_index.get(annotation.get("question_id"))
            if question is None:
                continue
            yield {"question": question, "annotation": annotation}
            yielded += 1
            if max_samples is not None and yielded >= max_samples:
                return

    # ---- GQA ---------------------------------------------------------------
    def gqa_questions(self, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Yield GQA question records from the top-level ``questionId`` object."""

        yield from self._streamer.iter_json_object(path)

    # ---- Dispatch ----------------------------------------------------------
    def iter_named(self, name: str, path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
        """Dispatch to a reader by logical name (``coco_images`` ... ``gqa_questions``)."""

        readers = {
            "coco_images": self.coco_images,
            "coco_annotations": self.coco_annotations,
            "coco_captions": self.coco_captions,
            "coco_categories": self.coco_categories,
            "vqa_questions": self.vqa_questions,
            "vqa_annotations": self.vqa_annotations,
            "gqa_questions": self.gqa_questions,
        }
        reader = readers.get(name)
        if reader is None:
            raise KeyError(f"Unknown annotation reader: {name!r}. Known: {sorted(readers)}")
        yield from reader(path)


# ---- Module-level convenience functions ------------------------------------
def iter_coco_images(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().coco_images(path)


def iter_coco_annotations(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().coco_annotations(path)


def iter_coco_captions(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().coco_captions(path)


def iter_vqa_questions(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().vqa_questions(path)


def iter_vqa_annotations(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().vqa_annotations(path)


def iter_vqa_pairs(
    questions_path: str | os.PathLike[str],
    annotations_path: str | os.PathLike[str],
    *,
    max_samples: Optional[int] = None,
) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().vqa_pairs(
        questions_path, annotations_path, max_samples=max_samples
    )


def iter_gqa_questions(path: str | os.PathLike[str]) -> Iterator[dict[str, Any]]:
    yield from AnnotationReader().gqa_questions(path)
