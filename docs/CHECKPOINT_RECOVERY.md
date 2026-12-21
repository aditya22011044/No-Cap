# NO-CAP AI — Checkpoint Recovery & Resume Protocol

Every model writes checkpoints independently under `checkpoints/<model_id>/` (protected by a per-model exclusive lock so concurrent jobs cannot corrupt files):

```text
checkpoints/<model_id>/
  last.pt                    # Most recent valid checkpoint
  best.pt                    # Best validation metric checkpoint
  previous.pt                # Previous valid checkpoint (corruption fallback)
  checkpoint_metadata.json   # Summary metadata
```

## 1. Atomic Saving & Validation

`CheckpointManager.save()` (`src/ml/training/checkpoint_manager.py`):
1. Writes to a temporary file inside the same directory.
2. Flushes and `fsync`s to disk.
3. Re-loads and validates required fields (`verify_after_write: true`).
4. Rotates the existing `last.pt` to `previous.pt` and atomically `os.replace`s the new file into `last.pt`.

## 2. Saved Checkpoint Fields

`checkpoint_schema_version`, `model_id`, `architecture_version`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `amp_scaler_state_dict`, `completed_epoch`, `current_epoch`, `global_step`, `optimizer_step`, `batch_position`, `best_validation_metric`, `early_stopping_state`, `training_history`, `training_config`, `feature_schema_hash`, `dataset_version`, `dataset_fingerprint`, `split_manifest_hash`, `python_random_state`, `numpy_random_state`, `torch_random_state`, `cuda_random_states`, `sampler_state`, `streaming_cursor`, and `completed_shard_ids` (only applicable non-`None` fields are stored).

## 3. Supported Recovery Scenarios (`ResumeManager`)

| Scenario | Behavior |
|---|---|
| **A — Interrupted mid-run** | Resubmitting the same `sbatch` script restores weights, optimizer, scheduler, AMP scaler, RNG states, and `ResumableSampler` / streaming progress from `last.pt`. |
| **B — Already completed** | When `completed_epoch + 1 >= max_epochs` and `force_retrain` is false, `ResumeManager` returns `skip` and preserves existing artifacts. |
| **C — Extended `max_epochs`** | Increasing `max_epochs` (e.g. `20 -> 30`) triggers `extend`: training resumes from the last weights and recomputes the scheduler horizon (`recompute_horizon`). |
| **D — Schema/architecture mismatch** | If `architecture_version`, `feature_schema_hash`, `dataset_fingerprint`, `split_manifest_hash`, `optimizer`, or `scheduler` changed, `ResumeManager` returns `reject` (`IncompatibleCheckpointError`) rather than silently corrupting training. |
| **E — Corrupted `last.pt`** | `CheckpointManager.load_latest_valid()` automatically falls back to `previous.pt` (`action=recover`) and logs the recovery source. |
| **F — Concurrent writes** | Per-model `filelock` prevents two jobs from training the same `model_id` simultaneously. |

## 4. Verification CLI

Inspect checkpoint health and recovery readiness without modifying any file:

```bash
python scripts/validate_checkpoints.py
```
