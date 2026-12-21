# NO-CAP AI — SLURM Execution Guide

Every computational notebook (`notebooks/00..13`) has its own independent SLURM script (`slurm/00..13`). Never loop all five model trainings into a single SLURM job.

## 1. Script Inventory

| Order | SLURM Script | Notebook | Partition / Resources |
|---|---|---|---|
| 00 | `slurm/00_environment_and_gpu_check.slurm` | `00_environment_and_gpu_check.ipynb` | `gpu`, 1 GPU, 4 CPUs, 16G, 1h |
| 01 | `slurm/01_dataset_inventory_and_validation.slurm` | `01_dataset_inventory_and_validation.ipynb` | `gpu` (configurable), 4 CPUs, 16G, 4h |
| 02 | `slurm/02_dataset_preprocessing.slurm` | `02_dataset_preprocessing.ipynb` | configurable (`NOCAP_REQUIRE_GPU=0`), 8 CPUs, 32G, 8h |
| 03 | `slurm/03_nocap_bench_construction.slurm` | `03_nocap_bench_construction.ipynb` | configurable (`NOCAP_REQUIRE_GPU=0`), 8 CPUs, 32G, 8h |
| 04 | `slurm/04_feature_extraction_and_caching.slurm` | `04_feature_extraction_and_caching.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 12h |
| 05 | `slurm/05_train_claim_verifier.slurm` | `05_train_claim_verifier.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 12h |
| 06 | `slurm/06_train_hallucination_classifier.slurm` | `06_train_hallucination_classifier.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 12h |
| 07 | `slurm/07_train_uncertainty_classifier.slurm` | `07_train_uncertainty_classifier.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 12h |
| 08 | `slurm/08_train_grounding_verifier.slurm` | `08_train_grounding_verifier.slurm` | `gpu`, 1 GPU, 8 CPUs, 32G, 12h |
| 09 | `slurm/09_train_video_verifier.slurm` | `09_train_video_verifier.ipynb` | `gpu`, 1 GPU, 8 CPUs, 48G, 24h |
| 10 | `slurm/10_model_evaluation.slurm` | `10_model_evaluation.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 8h |
| 11 | `slurm/11_hallusionbench_evaluation.slurm` | `11_hallusionbench_evaluation.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 8h |
| 12 | `slurm/12_hallusegbench_evaluation.slurm` | `12_hallusegbench_evaluation.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 8h |
| 13 | `slurm/13_research_experiments_and_ablation.slurm` | `13_research_experiments_and_ablation.ipynb` | `gpu`, 1 GPU, 8 CPUs, 32G, 8h |

## 2. Recommended Submission Order

```bash
# Phase 3: Environment check
sbatch slurm/00_environment_and_gpu_check.slurm

# Phase 4: Data preparation (sequential dependencies)
J1=$(sbatch --parsable slurm/01_dataset_inventory_and_validation.slurm)
J2=$(sbatch --parsable --dependency=afterok:$J1 slurm/02_dataset_preprocessing.slurm)
J3=$(sbatch --parsable --dependency=afterok:$J2 slurm/03_nocap_bench_construction.slurm)
J4=$(sbatch --parsable --dependency=afterok:$J3 slurm/04_feature_extraction_and_caching.slurm)

# Phase 5: Independent model training (each requests its own GPU)
sbatch --dependency=afterok:$J4 slurm/05_train_claim_verifier.slurm
sbatch --dependency=afterok:$J4 slurm/06_train_hallucination_classifier.slurm
sbatch --dependency=afterok:$J4 slurm/07_train_uncertainty_classifier.slurm
sbatch --dependency=afterok:$J4 slurm/08_train_grounding_verifier.slurm
sbatch --dependency=afterok:$J4 slurm/09_train_video_verifier.slurm
```

## 3. Graceful Signals & Interruption

- Training scripts request `#SBATCH --signal=B:USR1@300` (5 minutes before walltime).
- `request_stop` writes `NOCAP_STOP_FILE` (`checkpoints/<model_id>/stop-${SLURM_JOB_ID}.request`).
- `Trainer` polls `NOCAP_STOP_FILE` at safe optimizer boundaries, writes an atomic checkpoint, and exits cleanly.
- To manually trigger graceful checkpoint-and-stop on a running SLURM job:

```bash
scancel --signal=USR1 --batch <JOB_ID>
```

> **Note**: Plain `scancel <JOB_ID>` sends `SIGKILL` / `SIGTERM` directly and may terminate the process before an emergency checkpoint completes. Periodic checkpointing (`checkpoint_every_epochs`, `checkpoint_every_optimizer_steps`, `checkpoint_every_minutes`) remains the primary safeguard.
