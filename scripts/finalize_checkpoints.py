#!/usr/bin/env python3
"""Finalize trained NO-CAP AI checkpoints into deployment artifacts.

Reads trained checkpoints under ``checkpoints/<checkpoint_id>/``, reconstructs
and verifies each checkpoint's exact :class:`FeatureSchema` (asserting the hash
matches ``checkpoint['feature_schema_hash']``), writes deployment artifacts
under ``saved_models/<model_id>/`` via :func:`finalize_model`, verifies every
artifact, smoke-tests inference loading for all five canonical models, and
exports recorded checkpoint metrics/curves into ``artifacts/research/metrics.json``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from backend.app.models.loader import load_model, unload_all  # noqa: E402
from src.ml.features.feature_schema import FeatureSchema  # noqa: E402
from src.ml.training.artifact_manager import finalize_model, verify_completion  # noqa: E402
from src.ml.training.checkpoint_manager import CheckpointManager  # noqa: E402
from src.utils.io import atomic_write_json  # noqa: E402
from src.utils.paths import get_paths  # noqa: E402
from src.verification.taxonomy import (  # noqa: E402
    ANSWERABILITY_LABELS,
    ANSWERABILITY_TO_INDEX,
    GROUNDING_LABELS,
    GROUNDING_TO_INDEX,
    HALLUCINATION_CATEGORIES,
    HALLUCINATION_TO_INDEX,
    VERDICTS,
    VERDICT_TO_INDEX,
)

_DEFAULT_ENCODERS: Dict[str, str] = {
    "clip_features": "openai/clip-vit-base-patch32",
    "text_features": "sentence-transformers/all-MiniLM-L6-v2",
}


def _schema(dimensions: Dict[str, int]) -> FeatureSchema:
    return FeatureSchema(
        version="1.0",
        dtype="float16",
        dimensions=dimensions,
        encoders=dict(_DEFAULT_ENCODERS),
        preprocessing={},
    )


@dataclass(frozen=True)
class FinalizeSpec:
    model_id: str
    checkpoint_id: str
    architecture: str
    schema: FeatureSchema
    labels: Sequence[str]
    label_to_index: Dict[str, int]
    extra_config: Dict[str, Any]
    canonical: bool = False


_CLAIM_VERDICT_MAPPING = (list(VERDICTS), dict(VERDICT_TO_INDEX))
_HALLUCINATION_MAPPING = (list(HALLUCINATION_CATEGORIES), dict(HALLUCINATION_TO_INDEX))
_UNCERTAINTY_MAPPING = (list(ANSWERABILITY_LABELS), dict(ANSWERABILITY_TO_INDEX))
_GROUNDING_MAPPING = (list(GROUNDING_LABELS), dict(GROUNDING_TO_INDEX))

_SCHEMA_COCO_CLAIM = _schema(
    {
        "clip_features": 512,
        "text_features": 384,
        "region_features": 8,
        "detection_features": 10,
        "quality_features": 12,
    }
)
_SCHEMA_28_EVIDENCE = _schema(
    {
        "clip_features": 512,
        "text_features": 384,
        "quality_features": 12,
        "evidence_features": 16,
    }
)
_SCHEMA_HALLUCINATION = _schema(
    {
        "clip_features": 512,
        "text_features": 384,
        "detection_features": 10,
        "quality_features": 12,
        "evidence_features": 16,
    }
)
_SCHEMA_GROUNDING = _schema(
    {
        "clip_features": 512,
        "detection_features": 10,
        "quality_features": 12,
        "segmentation_features": 10,
    }
)
_SCHEMA_VIDEO = _schema(
    {
        "video_frame_features": 512,
        "text_features": 384,
    }
)


SPECS: tuple[FinalizeSpec, ...] = (
    # Five canonical models served by backend/app/models/registry.py
    FinalizeSpec(
        model_id="claim_verifier",
        checkpoint_id="claim_verifier",
        architecture="MultimodalClaimVerificationNetwork",
        schema=_SCHEMA_COCO_CLAIM,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "MultimodalClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
        },
        canonical=True,
    ),
    FinalizeSpec(
        model_id="hallucination_classifier",
        checkpoint_id="hallucination_classifier",
        architecture="HallucinationTypeClassifier",
        schema=_SCHEMA_HALLUCINATION,
        labels=_HALLUCINATION_MAPPING[0],
        label_to_index=_HALLUCINATION_MAPPING[1],
        extra_config={
            "architecture": "HallucinationTypeClassifier",
            "hidden_dim": 512,
            "dropout": 0.2,
            "labels": list(HALLUCINATION_CATEGORIES),
        },
        canonical=True,
    ),
    FinalizeSpec(
        model_id="uncertainty_classifier",
        checkpoint_id="uncertainty_classifier",
        architecture="UncertaintyClassifier",
        schema=_SCHEMA_28_EVIDENCE,
        labels=_UNCERTAINTY_MAPPING[0],
        label_to_index=_UNCERTAINTY_MAPPING[1],
        extra_config={
            "architecture": "UncertaintyClassifier",
            "hidden_dim": 256,
            "num_classes": 3,
            "dropout": 0.2,
            "labels": list(ANSWERABILITY_LABELS),
        },
        canonical=True,
    ),
    FinalizeSpec(
        model_id="grounding_verifier",
        checkpoint_id="grounding_verifier_hallu_data",
        architecture="GroundingReliabilityClassifier",
        schema=_SCHEMA_GROUNDING,
        labels=_GROUNDING_MAPPING[0],
        label_to_index=_GROUNDING_MAPPING[1],
        extra_config={
            "architecture": "GroundingReliabilityClassifier",
            "hidden_dim": 256,
            "num_classes": 4,
            "dropout": 0.2,
            "labels": list(GROUNDING_LABELS),
        },
        canonical=True,
    ),
    FinalizeSpec(
        model_id="video_verifier",
        checkpoint_id="video_verifier_msrvtt",
        architecture="VideoClaimVerificationNetwork",
        schema=_SCHEMA_VIDEO,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "VideoClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
            "temporal_encoder": "transformer",
            "default_frames": 16,
            "minimum_frames": 8,
            "maximum_frames": 32,
            "adaptive_sampling": True,
        },
        canonical=True,
    ),
    # Dataset-specific checkpoints preserved as standalone artifacts too
    FinalizeSpec(
        model_id="claim_verifier_hallusionbench",
        checkpoint_id="claim_verifier_hallusionbench",
        architecture="MultimodalClaimVerificationNetwork",
        schema=_SCHEMA_28_EVIDENCE,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "MultimodalClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
        },
    ),
    FinalizeSpec(
        model_id="claim_verifier_visual_genome",
        checkpoint_id="claim_verifier_visual_genome",
        architecture="MultimodalClaimVerificationNetwork",
        schema=_SCHEMA_28_EVIDENCE,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "MultimodalClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
        },
    ),
    FinalizeSpec(
        model_id="grounding_verifier_hallu_data",
        checkpoint_id="grounding_verifier_hallu_data",
        architecture="GroundingReliabilityClassifier",
        schema=_SCHEMA_GROUNDING,
        labels=_GROUNDING_MAPPING[0],
        label_to_index=_GROUNDING_MAPPING[1],
        extra_config={
            "architecture": "GroundingReliabilityClassifier",
            "hidden_dim": 256,
            "num_classes": 4,
            "dropout": 0.2,
            "labels": list(GROUNDING_LABELS),
        },
    ),
    FinalizeSpec(
        model_id="video_verifier_msrvtt",
        checkpoint_id="video_verifier_msrvtt",
        architecture="VideoClaimVerificationNetwork",
        schema=_SCHEMA_VIDEO,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "VideoClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
            "temporal_encoder": "transformer",
            "default_frames": 16,
            "minimum_frames": 8,
            "maximum_frames": 32,
            "adaptive_sampling": True,
        },
    ),
    FinalizeSpec(
        model_id="video_verifier_msvd_qa",
        checkpoint_id="video_verifier_msvd_qa",
        architecture="VideoClaimVerificationNetwork",
        schema=_SCHEMA_VIDEO,
        labels=_CLAIM_VERDICT_MAPPING[0],
        label_to_index=_CLAIM_VERDICT_MAPPING[1],
        extra_config={
            "architecture": "VideoClaimVerificationNetwork",
            "hidden_dim": 512,
            "num_classes": 3,
            "dropout": 0.2,
            "temporal_encoder": "transformer",
            "default_frames": 16,
            "minimum_frames": 8,
            "maximum_frames": 32,
            "adaptive_sampling": True,
        },
    ),
)


def _scalar_metrics(entry: Dict[str, Any]) -> Dict[str, float]:
    return {
        k: float(v)
        for k, v in entry.items()
        if isinstance(v, (int, float)) and not isinstance(v, bool)
    }


def _per_class_from_confusion(matrix: List[List[int]], labels: Sequence[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    n = len(matrix)
    for idx in range(n):
        tp = float(matrix[idx][idx])
        fp = float(sum(matrix[r][idx] for r in range(n)) - tp)
        fn = float(sum(matrix[idx][c] for c in range(n)) - tp)
        support = int(sum(matrix[idx]))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        label = labels[idx] if idx < len(labels) else f"class_{idx}"
        rows.append(
            {
                "label": label,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "support": support,
            }
        )
    return rows


def _best_entry(checkpoint: Dict[str, Any]) -> Dict[str, Any]:
    history = checkpoint.get("training_history") or []
    if not history:
        best_val = checkpoint.get("best_validation_metric")
        return {"best_validation_metric": float(best_val)} if best_val is not None else {}
    completed = checkpoint.get("completed_epoch")
    if completed is not None:
        for row in history:
            if row.get("epoch") == completed:
                return row
    return history[-1]


def _smoke_test_inference() -> None:
    import torch

    unload_all()
    dummy_specs = {
        "claim_verifier": {
            "clip_features": torch.zeros(1, 512),
            "text_features": torch.zeros(1, 384),
            "region_features": torch.zeros(1, 8),
            "detection_features": torch.zeros(1, 10),
            "quality_features": torch.zeros(1, 12),
        },
        "hallucination_classifier": {
            "clip_features": torch.zeros(1, 512),
            "text_features": torch.zeros(1, 384),
            "detection_features": torch.zeros(1, 10),
            "quality_features": torch.zeros(1, 12),
            "evidence_features": torch.zeros(1, 16),
        },
        "uncertainty_classifier": {
            "clip_features": torch.zeros(1, 512),
            "text_features": torch.zeros(1, 384),
            "quality_features": torch.zeros(1, 12),
            "evidence_features": torch.zeros(1, 16),
        },
        "grounding_verifier": {
            "clip_features": torch.zeros(1, 512),
            "detection_features": torch.zeros(1, 10),
            "quality_features": torch.zeros(1, 12),
            "segmentation_features": torch.zeros(1, 10),
        },
        "video_verifier": {
            "video_frame_features": torch.zeros(1, 8, 512),
            "text_features": torch.zeros(1, 384),
        },
    }
    for model_id, features in dummy_specs.items():
        inf = load_model(model_id, device="cpu")
        out = inf.predict(features)
        assert "logits" in out and "probabilities" in out, f"Unexpected output keys for {model_id}: {out.keys()}"
        print(f"  [inference ok] {model_id} -> keys={sorted(out.keys())}")
    unload_all()


def main() -> int:
    paths = get_paths()

    model_comparison: List[Dict[str, Any]] = []
    confusion_matrices: Dict[str, Any] = {}
    per_class_f1: Dict[str, Any] = {}
    loss_curves: Dict[str, Any] = {}
    experiment_configs: List[Dict[str, Any]] = []

    for spec in SPECS:
        ckpt_mgr = CheckpointManager(spec.checkpoint_id, paths=paths)
        best_ckpt = ckpt_mgr.load_best()
        last_ckpt = ckpt_mgr.load_last()

        expected_hash = best_ckpt.get("feature_schema_hash")
        actual_hash = spec.schema.hash()
        if expected_hash and expected_hash != actual_hash:
            raise RuntimeError(
                f"FeatureSchema hash mismatch for {spec.model_id} ({spec.checkpoint_id}): "
                f"expected {expected_hash}, got {actual_hash}"
            )

        best_row = _best_entry(best_ckpt)
        val_metrics = _scalar_metrics(best_row)
        full_history = last_ckpt.get("training_history") or best_ckpt.get("training_history") or []
        calibration = {
            "method": "none",
            "reason": "finalized from trained checkpoint (calibration split features not present locally)",
        }

        training_cfg = dict(best_ckpt.get("training_config") or {})
        training_cfg["source_checkpoint_id"] = spec.checkpoint_id

        extra = dict(spec.extra_config)
        extra["source_checkpoint_id"] = spec.checkpoint_id

        artifact_dir = finalize_model(
            spec.model_id,
            paths=paths,
            metrics=val_metrics,
            training_history=full_history,
            calibration=calibration,
            label_mapping={
                "labels": list(spec.labels),
                "label_to_index": dict(spec.label_to_index),
            },
            preprocessing=spec.schema.preprocessing,
            feature_schema=spec.schema,
            training_config=training_cfg,
            architecture_version=best_ckpt.get("architecture_version") or "1.0.0",
            state="READY",
            extra_config=extra,
            checkpoint_model_id=spec.checkpoint_id,
            foundation_model_dependencies=sorted(set(spec.schema.encoders.values())),
        )
        report = verify_completion(spec.model_id, paths=paths)
        if report["status"] != "complete":
            raise RuntimeError(f"Verification failed for {spec.model_id}: {report}")
        print(
            f"[finalized] {spec.model_id:<30} <- checkpoints/{spec.checkpoint_id:<30} "
            f"val_macro_f1={val_metrics.get('val_macro_f1', 0.0):.4f} dir={artifact_dir}"
        )

        # Collect real checkpoint metrics for Research Lab (unique per checkpoint run)
        if spec.canonical or spec.model_id == spec.checkpoint_id:
            # Avoid duplicating grounding_verifier_hallu_data and video_verifier_msrvtt in research charts
            if spec.model_id in {"grounding_verifier_hallu_data", "video_verifier_msrvtt"}:
                continue
            display_name = (
                f"{spec.model_id} ({best_ckpt.get('dataset_version', spec.checkpoint_id)})"
            )
            row: Dict[str, Any] = {
                "model": display_name,
                "dataset": str(best_ckpt.get("dataset_version") or spec.checkpoint_id),
                "best_epoch": int(best_row.get("epoch", best_ckpt.get("completed_epoch", 0))),
            }
            for k in ("val_accuracy", "val_macro_f1", "val_micro_f1", "val_loss", "train_loss"):
                if k in val_metrics:
                    row[k] = round(val_metrics[k], 6)
            model_comparison.append(row)

            cm = best_row.get("val_confusion_matrix")
            if isinstance(cm, list) and cm:
                confusion_matrices[display_name] = {
                    "labels": list(spec.labels),
                    "matrix": [[int(x) for x in r] for r in cm],
                }
                per_class_f1[display_name] = _per_class_from_confusion(cm, spec.labels)

            if full_history:
                loss_curves[display_name] = [
                    {
                        "epoch": int(item.get("epoch", idx)) + 1,
                        "train_loss": float(item["train_loss"]) if item.get("train_loss") is not None else None,
                        "val_loss": float(item["val_loss"]) if item.get("val_loss") is not None else None,
                    }
                    for idx, item in enumerate(full_history)
                ]

            experiment_configs.append(
                {
                    "model_id": spec.model_id,
                    "source_checkpoint_id": spec.checkpoint_id,
                    "dataset_version": best_ckpt.get("dataset_version"),
                    "architecture": spec.architecture,
                    "feature_schema_hash": actual_hash,
                    "best_validation_metric": best_ckpt.get("best_validation_metric"),
                    "completed_epoch": best_ckpt.get("completed_epoch"),
                    "global_step": best_ckpt.get("global_step"),
                    "training_config": training_cfg,
                }
            )

    research_payload = {
        "available": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_comparison": model_comparison,
        "confusion_matrices": confusion_matrices,
        "per_class_f1": per_class_f1,
        "loss_curves": loss_curves,
        "experiment_configs": experiment_configs,
    }
    research_path = paths.research / "metrics.json"
    atomic_write_json(research_path, research_payload)
    print(f"[research] wrote checkpoint-derived metrics to {research_path}")

    print("\nRunning inference smoke tests on all 5 canonical models...")
    _smoke_test_inference()
    print("\nAll models finalized and verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
