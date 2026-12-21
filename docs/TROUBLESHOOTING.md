# NO-CAP AI — Troubleshooting Guide

## 1. PyTorch / CUDA Architecture Mismatch on PARAM

- **Symptom**: `torch.cuda.is_available()` is `True`, but matrix multiplication / backward pass fails (`no kernel image is available for execution on the device`, e.g., on Blackwell `sm_120`).
- **Fix**: Run `python scripts/gpu_diagnostics.py` or `sbatch slurm/00_environment_and_gpu_check.slurm` to inspect `arch_list` and `compute_capability`. Do not overwrite cluster PyTorch with `pip install`; load the cluster's newer CUDA/PyTorch module or use a compatible user-owned Conda environment.

## 2. Jupyter Kernel Mismatch in SLURM Jobs

- **Symptom**: SLURM pre-flight fails with `Jupyter kernel uses a different Python executable`.
- **Fix**: Re-run `bash scripts/setup_environment.sh` inside the exact Conda environment (`CONDA_ROOT`, `NOCAP_CONDA_ENV`), or set `NOCAP_KERNEL` to the registered kernel name matching that Python executable.

## 3. Remote Kaggle Dataset Fails Under `strict_streaming`

- **Symptom**: `StreamingNotSupportedError` mentioning `.zip` or `.tar` archive packaging.
- **Fix**: Kaggle datasets packaged only as archives cannot be streamed record-by-record. Configure one of:
  - `remote.access_mode: bounded_cache` and `allow_temporary_cache: true` in `configs/datasets.yaml` (uses `max_cache_gb` LRU scratch storage), OR
  - `remote.access_mode: existing_mount` pointing to a cluster read-only mount, OR
  - `remote.access_mode: streaming_mirror` with verified dataset identity.

## 4. Compute Node Has No Internet Access

- **Symptom**: `scripts/check_remote_access.py --node-context compute` fails DNS/HTTPS checks, or foundation model loading fails with `allow_download=False`.
- **Fix**: Pre-stage foundation weights from a login/transfer node via `python scripts/prepare_foundation_models.py` (setting `HF_HOME` on shared storage), and use local datasets / `existing_mount` or pre-populated `bounded_cache` on compute nodes.

## 5. `ModelNotReadyError` (`HTTP 409`) in Backend

- **Symptom**: Calling `/api/analysis/image` or `/api/verification/claim` returns `409 Conflict` (`error_code: "model_not_ready"`).
- **Cause**: Custom models have not been trained/finalized under `saved_models/<model_id>/`, or required foundation models are unavailable offline.
- **Fix**: Check `GET /api/models/readiness` or the **Model Registry** UI page, train the models via `sbatch slurm/05..09_*.slurm`, and ensure `saved_models/<model_id>/manifest.json` has `state: "READY"`.

## 6. Corrupted Checkpoint (`last.pt`) After Node Failure

- **Fix**: Run `python scripts/validate_checkpoints.py`. `CheckpointManager` automatically falls back to `previous.pt` when `last.pt` is corrupt, and `ResumeManager` restores from `previous.pt` (`ACTION_RECOVER`).

## 7. Storage Quota Exceeded

- **Fix**: Inspect usage with `python scripts/cleanup_cache.py` (dry-run by default), then pass `--yes` to clear `.cache`, `HF_HOME`, and `KAGGLEHUB_CACHE`. `cleanup_cache.py` never deletes `checkpoints/` or `saved_models/`.
