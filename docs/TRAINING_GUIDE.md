# NO-CAP AI — Training Guide

## 1. Configuration Files (`configs/training/`)

Shared defaults live in `configs/training/common.yaml` and are overridden per model:
- `configs/training/claim_verifier.yaml`
- `configs/training/hallucination_classifier.yaml`
- `configs/training/uncertainty_classifier.yaml`
- `configs/training/grounding_verifier.yaml`
- `configs/training/video_verifier.yaml`

Key defaults (configurable without editing notebook code):
- `max_epochs: 20` (`15` for `video_verifier`)
- `batch_size: 64` (`16` with `gradient_accumulation_steps: 4` for `video_verifier`)
- `mixed_precision: auto` (selects `bf16` when supported, `fp16` on older CUDA, `fp32` fallback)
- `max_train_samples: 50000`, `max_validation_samples: 10000` (set `-1` for full-data runs)
- `resume_training: true`, `force_retrain: false`
- `allow_model_download: false`, `allow_full_dataset_download: false`

## 2. Independent Model Training Lifecycle

Notebooks `05` through `09` execute the same 17-step lifecycle via `src.ml.training.Trainer`:
1. Merge `training/common` + `training/<model_id>` YAML configs.
2. Validate CUDA/CPU environment and precision support.
3. Validate `processed_data/nocap_bench/nocap_bench.jsonl` and `processed_data/features/`.
4. Validate `FeatureSchema` and hash compatibility.
5. Load train / validation / calibration split datasets.
6. Build architecture via `Trainer.build_model(model_id, feature_schema, model_cfg)`.
7. Verify any existing completed artifact (`verify_completion`).
8. Discover existing checkpoints (`CheckpointManager`).
9. Decide resume action (`ResumeManager`: `fresh`, `resume`, `extend`, `skip`, `recover`, `reject`).
10. Run `Trainer.fit(...)` with exclusive file lock (`filelock`), deterministic `ResumableSampler`, gradient clipping, and periodic checkpointing.
11. Restore `best.pt` and evaluate validation metrics.
12. Log early-stopping state (`early_stopping_metric`, `patience`).
13. Select best checkpoint.
14. Fit calibration parameters on the **dedicated `calibration` split** (`fit_temperature` or `select_thresholds` + `SelectivePredictor`).
15. Serialize deployment artifacts via `finalize_model` (`model.safetensors` + JSON sidecars).
16. Save training summary and curves under `artifacts/training/<model_id>/`.
17. Release CUDA cache and Python objects.

## 3. Environment Variables for Training Runs

- `NOCAP_RESUME=1` (default) / `0`
- `NOCAP_FORCE_RETRAIN=0` (default) / `1`
- `NOCAP_CONDA_ENV=base`
- `NOCAP_KERNEL=nocap-ai`
- `NOCAP_ARTIFACT_ROOT=<path>` (redirects `checkpoints/` and `saved_models/` to fast/persistent cluster storage)
