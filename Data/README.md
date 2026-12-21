# Data directory

**This folder is intentionally almost empty in the repository.** The eight raw
datasets are large (tens of GB) and are **not committed** — git carries code and
trained weights only.

## What IS committed: trained weights

The deployable deliverable is the set of trained model artifacts in
[`../saved_models/`](../saved_models) (weights, configs, feature schemas,
calibration, metrics). Inference reads those artifacts plus the foundation
encoders and **never** touches the raw datasets. See
[../docs/MODEL_ARTIFACTS.md](../docs/MODEL_ARTIFACTS.md).

## What is NOT committed: the datasets

Populate this folder **only** to retrain a model, or to power the Dataset
Intelligence / benchmark pages. Expected layout (also see
[`../configs/datasets.yaml`](../configs/datasets.yaml) — discovery tolerates the
alternative names listed there):

| Dataset | This folder | Access | Role |
|---|---|---|---|
| COCO 2017 | remote · Kaggle `snikhilrao/coco-2017` | kaggle | train |
| VQA v2 | remote · Kaggle `mnhlfuch/vqa-v2` | kaggle | train |
| GQA | remote · Kaggle `ammarmasselhy/gqa-questions` | kaggle | train |
| MSR-VTT | `Data/MSRVTT` | local | train |
| MSVD-QA | `Data/MSVD_QA` | local | train |
| Visual Genome | `Data/Visual_Genome` | local | train |
| HalluSegBench | `Data/hallu_data` | local | external_benchmark |
| HallusionBench | `Data/HallusionBench-main` | local | external_benchmark |

After placing data, refresh the inventory:

```bash
python scripts/audit_datasets.py
```

Until a dataset is present, `/api/datasets` reports it as `missing`. This is
expected and does **not** affect inference, which runs from `saved_models/`.
