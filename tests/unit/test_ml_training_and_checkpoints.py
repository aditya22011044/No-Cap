"""Unit tests for schemas, manifests, checkpoint recovery, trainer, and calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.ml.calibration import (
    SelectivePredictor,
    TemperatureScaler,
    risk_coverage_curve,
    select_thresholds,
)
from src.ml.datasets import ClaimVerificationDataset, get_collator
from src.ml.features import FeatureSchema
from src.ml.registry_manifest import ModelManifest, build_registry, save_manifest
from src.ml.training import (
    ACTION_EXTEND,
    ACTION_RECOVER,
    ACTION_REJECT,
    ACTION_RESUME,
    ACTION_SKIP,
    CheckpointManager,
    ResumeManager,
    Trainer,
    finalize_model,
    verify_completion,
)
from src.utils.errors import ValidationError
from src.utils.paths import get_paths
from tests.fixtures.synthetic import build_synthetic_bench_and_cache


class _TinySyntheticNet(nn.Module):
    """Tiny 2-layer synthetic classifier used ONLY for checkpoint/trainer unit tests."""

    architecture_version = "0.1-test"
    num_classes = 3

    def __init__(self, in_dim: int = 16, num_classes: int = 3) -> None:
        super().__init__()
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, features):
        x = features["clip_features"].float()
        logits = self.fc(x)
        return {"logits": logits, "probabilities": torch.softmax(logits, dim=-1)}


class FeatureSchemaAndManifestTest(unittest.TestCase):
    def test_feature_schema_selection_and_hash_stability(self) -> None:
        schema = FeatureSchema(dtype="float16", dimensions={"clip_features": 16, "text_features": 12})
        self.assertEqual(schema.dim("clip_features"), 16)
        sub = schema.selected(["clip_features"])
        self.assertEqual(list(sub.groups()), ["clip_features"])
        self.assertNotEqual(schema.hash(), sub.hash())

    def test_manifest_and_registry_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = ModelManifest(model_id="claim_verifier", state="NOT_TRAINED")
            save_manifest(manifest, root=root)
            registry = build_registry(root=root)
            self.assertIn("claim_verifier", registry)
            self.assertEqual(registry["claim_verifier"]["state"], "NOT_TRAINED")


    def test_five_custom_architectures_construct_and_forward_on_synthetic_tensors(self) -> None:
        from src.ml.architectures import get_architecture

        schema = FeatureSchema(
            dtype="float32",
            dimensions={
                "clip_features": 16,
                "text_features": 12,
                "detection_features": 8,
                "quality_features": 6,
                "video_frame_features": 16,
            },
        )
        batch = {
            "clip_features": torch.randn(2, 16),
            "text_features": torch.randn(2, 12),
            "detection_features": torch.randn(2, 8),
            "quality_features": torch.randn(2, 6),
        }
        for model_id in ("claim_verifier", "hallucination_classifier", "uncertainty_classifier", "grounding_verifier"):
            arch = get_architecture(model_id)
            model = arch.from_feature_schema(schema, hidden_dim=16)
            out = model(batch)
            self.assertIn("logits", out)
            self.assertEqual(out["logits"].shape[0], 2)

        video_arch = get_architecture("video_verifier")
        video_model = video_arch.from_feature_schema(schema, hidden_dim=16)
        v_out = video_model(
            {"video_frame_features": torch.randn(2, 6, 16), "text_features": torch.randn(2, 12)},
            timestamps=torch.linspace(0.0, 2.0, 6).unsqueeze(0).expand(2, -1),
            attention_mask=torch.ones(2, 6, dtype=torch.bool),
        )
        self.assertEqual(v_out["logits"].shape, (2, 3))


class CheckpointAndResumeTest(unittest.TestCase):
    def test_checkpoint_save_corruption_recovery_and_resume_scenarios(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = get_paths(tmp)
            paths.ensure_runtime_dirs()
            mgr = CheckpointManager("claim_verifier", paths=paths)

            net = _TinySyntheticNet()
            opt = torch.optim.SGD(net.parameters(), lr=0.05)

            ckpt1 = mgr.build_checkpoint(
                model_id="claim_verifier",
                architecture_version="0.1-test",
                model_state_dict=net.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                completed_epoch=0,
                current_epoch=1,
                global_step=4,
                optimizer_step=4,
                best_validation_metric=0.5,
                training_config={"max_epochs": 2, "optimizer": "sgd", "scheduler": "none"},
                feature_schema_hash="hash_a",
            )
            mgr.save(ckpt1, is_best=True)

            ckpt2 = mgr.build_checkpoint(
                model_id="claim_verifier",
                architecture_version="0.1-test",
                model_state_dict=net.state_dict(),
                optimizer_state_dict=opt.state_dict(),
                completed_epoch=1,
                current_epoch=2,
                global_step=8,
                optimizer_step=8,
                best_validation_metric=0.6,
                training_config={"max_epochs": 2, "optimizer": "sgd", "scheduler": "none"},
                feature_schema_hash="hash_a",
            )
            mgr.save(ckpt2, is_best=True)

            self.assertTrue(mgr.last_path.exists())
            self.assertTrue(mgr.previous_path.exists())
            self.assertTrue(mgr.best_path.exists())

            # Scenario B: completed -> skip
            rm_skip = ResumeManager(
                "claim_verifier",
                paths=paths,
                architecture_version="0.1-test",
                feature_schema_hash="hash_a",
                training_config={"max_epochs": 2, "optimizer": "sgd", "scheduler": "none"},
            )
            self.assertEqual(rm_skip.decide(max_epochs=2).action, ACTION_SKIP)

            # Scenario C: extend max_epochs 2 -> 5
            self.assertEqual(rm_skip.decide(max_epochs=5).action, ACTION_EXTEND)

            # Scenario D: incompatible schema -> reject
            rm_bad = ResumeManager(
                "claim_verifier",
                paths=paths,
                architecture_version="0.1-test",
                feature_schema_hash="hash_CHANGED",
                training_config={"max_epochs": 5, "optimizer": "sgd", "scheduler": "none"},
            )
            self.assertEqual(rm_bad.decide(max_epochs=5).action, ACTION_REJECT)

            # Scenario E: corrupt last.pt -> recover from previous.pt
            mgr.last_path.write_bytes(b"corrupted-checkpoint-bytes")
            loaded, src = mgr.load_latest_valid()
            self.assertEqual(src, mgr.previous_path)
            self.assertEqual(loaded["completed_epoch"], 0)
            self.assertEqual(rm_skip.decide(max_epochs=2).action, ACTION_RECOVER)

    def test_trainer_resume_and_artifact_finalization_on_synthetic_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = get_paths(root)
            paths.ensure_runtime_dirs()
            records, cache, schema, _ = build_synthetic_bench_and_cache(root, num_samples=18, include_video=False)

            train_ds = ClaimVerificationDataset(records, cache, split="train")
            val_ds = ClaimVerificationDataset(records, cache, split="validation")
            cfg = {
                "device": "cpu",
                "mixed_precision": "fp32",
                "batch_size": 4,
                "max_epochs": 1,
                "learning_rate": 0.01,
                "optimizer": "adamw",
                "scheduler": "none",
                "num_workers": 0,
                "early_stopping_patience": 3,
                "early_stopping_metric": "val_macro_f1",
                "early_stopping_mode": "max",
                "checkpoint_every_optimizer_steps": 0,
                "checkpoint_every_minutes": 0,
            }

            net1 = _TinySyntheticNet(in_dim=16)
            t1 = Trainer(
                "claim_verifier",
                net1,
                train_dataset=train_ds,
                validation_dataset=val_ds,
                collate_fn=get_collator("single_label"),
                config=cfg,
                paths=paths,
                feature_schema=schema,
                task="single_label",
            )
            res1 = t1.fit(max_epochs=1)
            self.assertTrue(res1["trained"])

            # Extend to 2 epochs -> Scenario C / resume from epoch 1
            cfg2 = dict(cfg, max_epochs=2)
            net2 = _TinySyntheticNet(in_dim=16)
            t2 = Trainer(
                "claim_verifier",
                net2,
                train_dataset=train_ds,
                validation_dataset=val_ds,
                collate_fn=get_collator("single_label"),
                config=cfg2,
                paths=paths,
                feature_schema=schema,
                task="single_label",
            )
            rm2 = ResumeManager(
                "claim_verifier",
                paths=paths,
                architecture_version=net2.architecture_version,
                feature_schema_hash=schema.hash(),
                training_config=t2.training_config_snapshot or {"optimizer": "adamw", "scheduler": "none"},
            )
            decision = rm2.decide(max_epochs=2)
            self.assertIn(decision.action, {ACTION_RESUME, ACTION_EXTEND})
            res2 = t2.fit(max_epochs=2)
            self.assertTrue(res2["trained"])

            art_dir = finalize_model(
                "claim_verifier",
                paths=paths,
                metrics={"macro_f1": 0.5},
                training_history=res2["history"],
                calibration={"method": "temperature", "temperature": 1.0},
                label_mapping={"labels": ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"]},
                preprocessing={},
                feature_schema=schema,
                training_config=t2.training_config_snapshot,
                architecture_version=net2.architecture_version,
                state="READY",
            )
            self.assertTrue((art_dir / "model.safetensors").exists())
            report = verify_completion("claim_verifier", paths=paths)
            self.assertEqual(report["status"], "complete")


class CalibrationTest(unittest.TestCase):
    def test_temperature_scaler_rejects_test_split_and_calibrates(self) -> None:
        with self.assertRaises(ValidationError):
            TemperatureScaler(split="test")

        rng = np.random.default_rng(0)
        logits = rng.normal(size=(30, 3)).astype(np.float32)
        labels = rng.integers(0, 3, size=(30,))
        scaler = TemperatureScaler(split="calibration").fit(logits, labels, max_iter=10)
        probs = scaler.transform(logits)
        self.assertEqual(probs.shape, (30, 3))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(30), atol=1e-5)

    def test_threshold_selection_and_selective_prediction(self) -> None:
        scores = np.array([[0.9, 0.1], [0.2, 0.8], [0.6, 0.4], [0.1, 0.3]])
        targets = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
        sel = select_thresholds(scores, targets, labels=["OBJ", "ATTR"])
        self.assertIn("OBJ", sel["thresholds"])
        self.assertIn("ATTR", sel["thresholds"])

        conf = np.array([0.95, 0.85, 0.55, 0.35])
        corr = np.array([True, True, False, False])
        curve = risk_coverage_curve(conf, corr, n_points=10)
        self.assertGreaterEqual(len(curve), 2)
        sp = SelectivePredictor(split="calibration").fit(conf, corr, target_risk=0.1)
        out = sp.predict(np.array([[0.95, 0.05], [0.51, 0.49]]))
        self.assertTrue(out["answered"][0])


if __name__ == "__main__":
    unittest.main()
