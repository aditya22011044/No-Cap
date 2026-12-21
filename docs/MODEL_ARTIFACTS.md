# NO-CAP AI — Model Artifacts & Registry

## 1. Saved Model Layout

Finalized deployment artifacts are written by `finalize_model()` (`src/ml/training/artifact_manager.py`) under `saved_models/<model_id>/`:

```text
saved_models/<model_id>/
  model.safetensors      # SafeTensors weights (CPU-mapped, no pickle)
  config.json            # Architecture & resolved training configuration
  feature_schema.json    # Feature groups, dimensions, encoders, hash
  label_mapping.json     # Canonical class/category labels & indices
  preprocessing.json     # Preprocessing metadata
  calibration.json       # Temperature / per-category thresholds / selective threshold
  metrics.json           # Validation metrics
  training_history.json  # Per-epoch training & validation history
  manifest.json          # ModelManifest (state, checksum, compatibility, timestamp)
```

Classical ML baselines are stored separately under `saved_models/baselines/` using `joblib`. Untrusted pickle artifacts are never loaded.

## 2. Model Lifecycle States (`src/ml/registry_manifest.py`)

`NOT_PREPARED` -> `NOT_TRAINED` -> `CHECKPOINT_AVAILABLE` -> `TRAINING` -> `TRAINED` -> `READY` -> `LOADED` (or `INCOMPATIBLE` / `ERROR`).

`build_registry()` aggregates individual `saved_models/<model_id>/manifest.json` files dynamically to avoid concurrent write races on a single shared JSON file.

## 3. Completion & Transfer CLI

Verify completion (used at the end of every training SLURM script):

```bash
python -m src.ml.training.artifact_manager --model-id claim_verifier --verify-completion
```

Exit codes:
- `0`: Artifact complete and valid (`READY` / `TRAINED`).
- `1`: Missing or unreadable artifact (no valid checkpoint fallback).
- `3`: Graceful checkpoint-only stop (valid checkpoint exists, training not yet finalized).
- `4`: Artifact present but invalid/corrupted.

When transferring trained artifacts from PARAM to a local serving workstation, copy `saved_models/` (not `checkpoints/` or `Data/`) and run `python scripts/validate_project.py` + start the backend.
