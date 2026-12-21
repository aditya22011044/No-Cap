"""Deterministic synthetic fixtures (never downloads data or model weights)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from src.data.schema import NOCAPBenchRecord
from src.ml.features import FeatureCache, FeatureSchema
from src.verification.taxonomy import (
    HALLUCINATION_CATEGORIES,
    VERDICT_CONTRADICTED,
    VERDICT_INSUFFICIENT,
    VERDICT_SUPPORTED,
)


def make_synthetic_image(path: Path, size: Tuple[int, int] = (32, 32), color: Tuple[int, int, int] = (180, 40, 40)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path)
    return path


def make_synthetic_mask(path: Path, size: Tuple[int, int] = (32, 32)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    arr[4:16, 4:16] = 255
    Image.fromarray(arr, mode="L").save(path)
    return path


def build_synthetic_coco_dir(root: Path) -> Path:
    coco_root = root / "coco2017"
    ann_dir = coco_root / "annotations"
    img_dir = coco_root / "val2017"
    ann_dir.mkdir(parents=True, exist_ok=True)
    make_synthetic_image(img_dir / "000000000001.jpg")
    instances = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 32, "height": 32}],
        "categories": [{"id": 1, "name": "bicycle"}],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "bbox": [2.0, 2.0, 10.0, 10.0],
                "area": 100.0,
                "segmentation": [[2.0, 2.0, 12.0, 2.0, 12.0, 12.0, 2.0, 12.0]],
                "iscrowd": 0,
            }
        ],
    }
    (ann_dir / "instances_val2017.json").write_text(json.dumps(instances), encoding="utf-8")
    captions = {
        "images": [{"id": 1, "file_name": "000000000001.jpg", "width": 32, "height": 32}],
        "annotations": [{"id": 20, "image_id": 1, "caption": "A red bicycle parked outside."}],
    }
    (ann_dir / "captions_val2017.json").write_text(json.dumps(captions), encoding="utf-8")
    return coco_root


def build_synthetic_vqa_dir(root: Path) -> Path:
    vqa_root = root / "vqa_v2"
    vqa_root.mkdir(parents=True, exist_ok=True)
    questions = {
        "questions": [
            {"image_id": 1, "question_id": 1001, "question": "What color is the bicycle?"},
        ]
    }
    annotations = {
        "annotations": [
            {
                "image_id": 1,
                "question_id": 1001,
                "multiple_choice_answer": "red",
                "answers": [{"answer": "red"}, {"answer": "red"}, {"answer": "maroon"}],
            }
        ]
    }
    (vqa_root / "v2_OpenEnded_mscoco_val2017_questions.json").write_text(json.dumps(questions), encoding="utf-8")
    (vqa_root / "v2_mscoco_val2017_annotations.json").write_text(json.dumps(annotations), encoding="utf-8")
    return vqa_root


def build_synthetic_gqa_dir(root: Path) -> Path:
    gqa_root = root / "GQA"
    gqa_root.mkdir(parents=True, exist_ok=True)
    questions = {
        "q1": {
            "imageId": "2401",
            "question": "Is the dog to the left of the chair?",
            "answer": "yes",
            "fullAnswer": "Yes, the dog is to the left of the chair.",
            "types": {"structural": "verify", "semantic": "rel"},
        }
    }
    (gqa_root / "val_balanced_questions.json").write_text(json.dumps(questions), encoding="utf-8")
    return gqa_root


def build_synthetic_vg_dir(root: Path) -> Path:
    vg_root = root / "Visual_Genome"
    (vg_root / "VG_100K").mkdir(parents=True, exist_ok=True)
    make_synthetic_image(vg_root / "VG_100K" / "2401.jpg")
    scene_graphs = [
        {
            "image_id": 2401,
            "objects": [{"object_id": 1, "names": ["dog"], "x": 2, "y": 2, "w": 8, "h": 8, "attributes": ["brown"]}],
            "relationships": [{"relationship_id": 1, "predicate": "next to", "subject_id": 1, "object_id": 2}],
        }
    ]
    (vg_root / "scene_graphs.json").write_text(json.dumps(scene_graphs), encoding="utf-8")
    return vg_root


def build_synthetic_hallusegbench_dir(root: Path) -> Path:
    hs_root = root / "hallu_data"
    testing_dir = hs_root / "testing"
    masks_dir = hs_root / "testing_masks"
    testing_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    make_synthetic_image(testing_dir / "pair1_orig.png")
    make_synthetic_image(testing_dir / "pair1_cf.png", color=(40, 180, 40))
    make_synthetic_mask(masks_dir / "pair1_mask.png")
    meta = [
        {
            "pair_id": "pair_1",
            "image": "testing/pair1_orig.png",
            "counterfactual_image": "testing/pair1_cf.png",
            "original_category": "apple",
            "replacement_category": "tomato",
            "mask_path": "testing_masks/pair1_mask.png",
            "question": "Locate the apple.",
        }
    ]
    (hs_root / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
    return hs_root


def build_synthetic_hallusionbench_dir(root: Path) -> Path:
    hb_root = root / "HallusionBench-main"
    img_dir = hb_root / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    make_synthetic_image(img_dir / "hb_1.png")
    data = [
        {
            "category": "VD",
            "subcategory": "illusion",
            "visual_input": "1",
            "filename": "images/hb_1.png",
            "question": "Are the two lines equal in length?",
            "gt_answer": "1",
        }
    ]
    (hb_root / "HallusionBench.json").write_text(json.dumps(data), encoding="utf-8")
    return hb_root


def build_synthetic_bench_and_cache(
    root: Path,
    *,
    num_samples: int = 24,
    include_video: bool = True,
) -> Tuple[List[NOCAPBenchRecord], FeatureCache, FeatureSchema, Dict[str, Dict[str, np.ndarray]]]:
    rng = np.random.default_rng(7)
    splits = ["train", "train", "train", "validation", "calibration", "test"]
    verdicts = [VERDICT_SUPPORTED, VERDICT_CONTRADICTED, VERDICT_INSUFFICIENT]
    records: List[NOCAPBenchRecord] = []
    dims = {
        "clip_features": 16,
        "text_features": 12,
        "detection_features": 8,
        "quality_features": 6,
    }
    if include_video:
        dims["video_frame_features"] = 16

    schema = FeatureSchema(dtype="float16", dimensions=dims)
    cache = FeatureCache(root / "features", dtype="float16", shard_size=64)
    cache.configure(feature_groups=[k for k in dims if k != "video_frame_features"], dims=dims)

    sample_ids: List[str] = []
    group_arrays: Dict[str, List[np.ndarray]] = {k: [] for k in dims if k != "video_frame_features"}
    video_sequences: Dict[str, Dict[str, np.ndarray]] = {}

    for i in range(num_samples):
        sid = f"syn_{i:03d}"
        split = splits[i % len(splits)]
        verdict = verdicts[i % len(verdicts)]
        hall_cats = [HALLUCINATION_CATEGORIES[i % 4]] if verdict == VERDICT_CONTRADICTED else []
        is_video = include_video and (i % 2 == 0)
        rec = NOCAPBenchRecord(
            sample_id=sid,
            source_dataset="msrvtt" if is_video else "coco2017",
            source_record_id=sid,
            canonical_media_id=f"media_{i:03d}",
            media_id=f"media_{i:03d}",
            media_type="video" if is_video else "image",
            media_reference=f"synthetic://{sid}",
            video_id=f"vid_{i:03d}" if is_video else None,
            image_id=None if is_video else f"img_{i:03d}",
            claim_text="A red bicycle is near a dog.",
            claim_type="OBJECT",
            verdict=verdict,
            hallucination_type=hall_cats,
            bounding_boxes=[{"bbox": [2.0, 2.0, 12.0, 12.0], "label": "bicycle"}] if i % 3 != 2 else [],
            split=split,
        )
        records.append(rec)
        sample_ids.append(sid)
        for group in group_arrays:
            group_arrays[group].append(rng.normal(size=(dims[group],)).astype(np.float32))
        if is_video:
            t_len = 10
            video_sequences[sid] = {
                "frames": rng.normal(size=(t_len, dims["video_frame_features"])).astype(np.float32),
                "timestamps": np.linspace(0.0, 4.0, t_len, dtype=np.float32),
            }

    stacked = {g: np.vstack(vals) for g, vals in group_arrays.items()}
    cache.write_shard(0, sample_ids, stacked)
    return records, cache, schema, video_sequences
