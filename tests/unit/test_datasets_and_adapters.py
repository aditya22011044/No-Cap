"""Unit tests for dataset adapters, normalization, claim generation and leakage control."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.data.adapters import (
    CocoAdapter,
    GqaAdapter,
    HalluSegBenchAdapter,
    HallusionBenchAdapter,
    MSRVTTAdapter,
    MSVDQAAdapter,
    VisualGenomeAdapter,
    VqaAdapter,
)
from src.data.claim_generation import generate_synthetic_claims, split_by_supervision
from src.data.leakage import (
    assign_splits,
    canonical_media_id,
    cross_dataset_duplicates,
    exact_duplicates,
    perceptual_hash,
    split_fingerprint,
)
from src.data.schema import NOCAPBenchRecord
from src.verification.taxonomy import VERDICT_SUPPORTED
from tests.fixtures.synthetic import (
    build_synthetic_coco_dir,
    build_synthetic_gqa_dir,
    build_synthetic_hallusegbench_dir,
    build_synthetic_hallusionbench_dir,
    build_synthetic_vg_dir,
    build_synthetic_vqa_dir,
    make_synthetic_image,
)


class DatasetAdaptersTest(unittest.TestCase):
    def test_coco_adapter_parses_and_never_treats_absence_as_proof(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            coco_root = build_synthetic_coco_dir(Path(tmp))
            adapter = CocoAdapter(coco_root)
            disc = adapter.discover()
            self.assertTrue(disc.available)
            self.assertEqual(disc.media_files, 1)
            records = list(adapter.normalize(max_samples=10))
            self.assertGreaterEqual(len(records), 1)
            for rec in records:
                self.assertEqual(rec.source_dataset, "coco2017")
                self.assertEqual(rec.verdict, VERDICT_SUPPORTED)

    def test_vqa_adapter_preserves_human_answers_and_maps_coco(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            coco_root = build_synthetic_coco_dir(root)
            vqa_root = build_synthetic_vqa_dir(root)
            adapter = VqaAdapter(vqa_root, media_provider_root=coco_root)
            disc = adapter.discover()
            self.assertTrue(disc.available)
            records = list(adapter.normalize(max_samples=10))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].reference_answer, "red")
            self.assertIn("maroon", records[0].human_answers or [])

    def test_gqa_and_visual_genome_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gqa_root = build_synthetic_gqa_dir(root)
            vg_root = build_synthetic_vg_dir(root)
            gqa = GqaAdapter(gqa_root, media_provider_root=vg_root)
            vg = VisualGenomeAdapter(vg_root)
            self.assertTrue(gqa.discover().available)
            self.assertTrue(vg.discover().available)
            gqa_records = list(gqa.normalize(max_samples=5))
            vg_records = list(vg.normalize(max_samples=5))
            self.assertEqual(len(gqa_records), 1)
            self.assertGreaterEqual(len(vg_records), 1)

    def test_hallusegbench_and_hallusionbench_external_adapters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hs_root = build_synthetic_hallusegbench_dir(root)
            # HalluSegBenchAdapter specifically expects gpt_object_swap_instructions.json
            (hs_root / "gpt_object_swap_instructions.json").write_text(
                json.dumps(
                    [
                        {
                            "pair_id": "p1",
                            "image_file": "pair1_orig.png",
                            "original_label": "apple",
                            "new_label": "tomato",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            hs = HalluSegBenchAdapter(hs_root)
            self.assertTrue(hs.discover().available)
            hs_records = list(hs.normalize(max_samples=5))
            self.assertEqual(len(hs_records), 1)
            self.assertIsNone(hs_records[0].verdict)  # synthetic edits are not ground truth

            hb_root = build_synthetic_hallusionbench_dir(root)
            hb = HallusionBenchAdapter(hb_root)
            self.assertTrue(hb.discover().available)
            hb_records = list(hb.normalize(max_samples=5))
            self.assertEqual(len(hb_records), 1)
            self.assertEqual(hb.audit()["evaluable_questions"], 1)

    def test_video_adapters_handle_missing_videos_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            msrvtt_dir = root / "MSRVTT"
            msrvtt_dir.mkdir()
            (msrvtt_dir / "captions.json").write_text(
                json.dumps({"sentences": [{"video_id": "video0", "caption": "A person runs."}]}),
                encoding="utf-8",
            )
            msvd_dir = root / "MSVD_QA"
            msvd_dir.mkdir()
            (msvd_dir / "test_qa.json").write_text(
                json.dumps([{"video_id": 1, "question": "Who is running?", "answer": "man"}]),
                encoding="utf-8",
            )
            msrvtt = MSRVTTAdapter(msrvtt_dir)
            msvd = MSVDQAAdapter(msvd_dir)
            self.assertIsInstance(msrvtt.discover().available, bool)
            self.assertIsInstance(msvd.discover().available, bool)


class LeakageAndClaimGenerationTest(unittest.TestCase):
    def test_group_splits_keep_same_media_and_pairs_together_and_benchmarks_independent(self) -> None:
        records = [
            NOCAPBenchRecord(
                sample_id=f"c_{i}",
                source_dataset="coco2017" if i < 16 else "vqa_v2",
                canonical_media_id=f"img_{i % 6}",
                media_type="image",
                claim_text="A dog runs.",
            )
            for i in range(20)
        ]
        # Counterfactual pair on separate media ids must land in the same split
        records.append(
            NOCAPBenchRecord(
                sample_id="cf_a",
                source_dataset="visual_genome",
                canonical_media_id="cf_img_a",
                pair_id="pair_42",
                media_type="image",
                claim_text="Apple present.",
            )
        )
        records.append(
            NOCAPBenchRecord(
                sample_id="cf_b",
                source_dataset="visual_genome",
                canonical_media_id="cf_img_b",
                pair_id="pair_42",
                media_type="image",
                claim_text="Tomato present.",
            )
        )
        # External benchmarks stay in test
        records.append(
            NOCAPBenchRecord(
                sample_id="hb_1",
                source_dataset="hallusionbench",
                canonical_media_id="hb_img_1",
                media_type="image",
                claim_text="Test",
            )
        )

        split_map = assign_splits(records, seed="42")
        by_media: dict[str, set[str]] = {}
        for rec in records:
            sp = split_map[rec.sample_id]
            rec.split = sp
            if rec.source_dataset == "hallusionbench":
                self.assertEqual(sp, "test")
                continue
            by_media.setdefault(canonical_media_id(rec), set()).add(sp)
        for media_id, splits in by_media.items():
            self.assertEqual(len(splits), 1, f"Media {media_id} leaked across splits: {splits}")

        cf_splits = {split_map[r.sample_id] for r in records if r.pair_id == "pair_42"}
        self.assertEqual(len(cf_splits), 1)
        fp1 = split_fingerprint(split_map)
        fp2 = split_fingerprint(split_map)
        self.assertEqual(fp1, fp2)

    def test_exact_perceptual_and_cross_dataset_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = make_synthetic_image(root / "a.png", color=(100, 120, 140))
            p2 = make_synthetic_image(root / "b.png", color=(100, 120, 140))
            dups = exact_duplicates([p1, p2])
            self.assertEqual(len(dups), 1)
            self.assertIsNotNone(perceptual_hash(p1))

            cross = cross_dataset_duplicates({"coco2017": [p1], "vqa_v2": [p2]})
            self.assertEqual(len(cross), 1)

    def test_synthetic_claims_not_assumed_false_and_supervision_separated(self) -> None:
        rec = NOCAPBenchRecord(
            sample_id="r1",
            source_dataset="coco2017",
            canonical_media_id="m1",
            media_type="image",
            target_object="bicycle",
            target_count=2,
            claim_text="There are 2 bicycles.",
            verdict=VERDICT_SUPPORTED,
        )
        candidates = list(generate_synthetic_claims([rec], object_swaps={"bicycle": "motorcycle"}))
        self.assertEqual(len(candidates), 1)
        self.assertIsNone(candidates[0].verdict)
        self.assertFalse(candidates[0].is_human_validated)
        split = split_by_supervision(candidates)
        self.assertEqual(len(split["weakly_supervised"]), 1)
        self.assertEqual(len(split["human_validated"]), 0)


if __name__ == "__main__":
    unittest.main()
