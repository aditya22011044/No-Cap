"""Collate functions for the dataset layer.

Includes attention-mask aware padding for variable-length video sequences and
padding of variable-count ground-truth boxes. ``torch`` is imported lazily.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence

from src.utils.errors import DependencyError

try:  # torch is optional at import time.
    import torch
except Exception:  # pragma: no cover - torch optional
    torch = None  # type: ignore[assignment]


def _require_torch() -> None:
    if torch is None:  # pragma: no cover
        raise DependencyError(
            "PyTorch is required for collate functions.",
            hint="Install a cluster-provided torch build (see docs/GPU_SETUP.md).",
        )


#: Keys that must always be returned as a plain list of strings.
_STRING_KEYS = ("sample_id",)

#: Keys holding variable-length ``[T, D]`` sequences.
_SEQUENCE_KEYS = ("video_frame_features", "sequence")


def _stack_or_list(key: str, values: List[Any]) -> Any:
    if key in _STRING_KEYS:
        return values
    if all(torch.is_tensor(v) for v in values):
        shapes = {tuple(v.shape) for v in values}
        if len(shapes) == 1:
            return torch.stack(values)
        return values
    return values


def collate_items(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Stack fixed-shape tensors and leave ragged values as lists."""

    _require_torch()
    batch: Dict[str, Any] = {}
    for key in items[0].keys():
        batch[key] = _stack_or_list(key, [item[key] for item in items if key in item])
    return batch


def _pad_sequence_matrix(sequences: List[Any]) -> tuple[Any, Any]:
    """Pad ``[Ti, D]`` sequences to ``[B, Tmax, D]`` with a boolean mask."""

    lengths = [int(seq.shape[0]) for seq in sequences]
    max_len = max(lengths) if lengths else 0
    dim = int(sequences[0].shape[1]) if sequences and sequences[0].ndim == 2 else 0
    padded = torch.zeros((len(sequences), max_len, dim), dtype=sequences[0].dtype if sequences else torch.float32)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.bool)
    for i, seq in enumerate(sequences):
        length = int(seq.shape[0])
        if length:
            padded[i, :length] = seq.to(padded.dtype)
            mask[i, :length] = True
    return padded, mask


def collate_video(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate video items, padding frames and producing an attention mask."""

    _require_torch()
    batch: Dict[str, Any] = {"sample_id": [item["sample_id"] for item in items]}
    frames = [item["video_frame_features"] for item in items]
    padded, mask = _pad_sequence_matrix(frames)
    batch["video_frame_features"] = padded
    batch["frames_attention_mask"] = mask

    lengths = mask.sum(dim=1)
    timestamps = torch.zeros_like(mask, dtype=torch.float32)
    for i, item in enumerate(items):
        ts = torch.as_tensor(item.get("timestamps", []), dtype=torch.float32)
        length = min(int(ts.shape[0]), timestamps.shape[1])
        if length:
            timestamps[i, :length] = ts[:length]
    batch["timestamps"] = timestamps

    for key in ("label", "has_label"):
        if key in items[0]:
            batch[key] = torch.stack([item[key] for item in items])
    batch["lengths"] = lengths

    # Carry through the remaining (non-sequence) feature groups, e.g. the claim
    # embedding ``text_features`` and ``quality_features`` the video model needs.
    handled = {"sample_id", "video_frame_features", "attention_mask", "timestamps", "label", "has_label", "lengths"}
    for key in items[0].keys():
        if key in handled:
            continue
        batch[key] = _stack_or_list(key, [item[key] for item in items if key in item])
    return batch


def _collate_with_boxes(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    batch = collate_items(items)
    boxes = batch.get("gt_boxes")
    if isinstance(boxes, list):  # ragged number of boxes per sample
        max_boxes = max((int(b.shape[0]) for b in boxes), default=0)
        padded = torch.zeros((len(boxes), max_boxes, 4), dtype=torch.float32)
        box_mask = torch.zeros((len(boxes), max_boxes), dtype=torch.bool)
        for i, box in enumerate(boxes):
            count = int(box.shape[0])
            if count:
                padded[i, :count] = box
                box_mask[i, :count] = True
        batch["gt_boxes"] = padded
        batch["gt_box_mask"] = box_mask
    return batch


def collate_classification(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collator for single-label datasets (claim verifier, uncertainty)."""

    return collate_items(items)


def collate_multilabel(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collator for the multi-label hallucination dataset."""

    return collate_items(items)


def collate_grounding(items: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Collator for the grounding dataset (pads ground-truth boxes)."""

    return _collate_with_boxes(items)


_COLLATORS: Dict[str, Callable[[Sequence[Dict[str, Any]]], Dict[str, Any]]] = {
    "single_label": collate_classification,
    "classification": collate_classification,
    "multi_label": collate_multilabel,
    "multilabel": collate_multilabel,
    "grounding": collate_grounding,
    "video": collate_video,
}


def get_collator(task: str) -> Callable[[Sequence[Dict[str, Any]]], Dict[str, Any]]:
    """Return the collate function registered for ``task``."""

    try:
        return _COLLATORS[task]
    except KeyError as exc:
        raise DependencyError(
            f"Unknown collate task '{task}'. Known: {sorted(_COLLATORS)}.",
        ) from exc


__all__ = [
    "collate_items",
    "collate_classification",
    "collate_multilabel",
    "collate_grounding",
    "collate_video",
    "get_collator",
]
