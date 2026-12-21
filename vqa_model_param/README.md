# `vqa_model_param` — Standalone PARAM Shavak GPU Training Bundle (`uncertainty_classifier`)

Self-contained bundle that trains **Model 3 (`uncertainty_classifier`)** on VQA v2 on PARAM Shavak
(`NVIDIA RTX PRO 5000 Blackwell`). The dataset is supplied as a **local archive** — no Kaggle
download is performed unless you explicitly opt in.

## 1. Transfer to PARAM Shavak

Upload and extract the bundle, then place the dataset archive next to it:

```bash
unzip vqa_model_param.zip
cd vqa_model_param

# Dataset (place next to this folder, or inside ./Data/):
#   ../vqa_v2.zip        -> required: VQA v2 questions + annotations JSON
#   ../coco2017.zip      -> optional: COCO 2017 images (or set NOCAP_COCO_ZIP)
```

The archives are **auto-detected** (`*vqa*.zip` / `*coco*.zip`) and extracted once into local
working storage (`$NOCAP_SCRATCH/datasets`, default `/tmp/$USER/nocap/datasets`). You can also be
explicit:

- `NOCAP_VQA_ZIP=/path/to/vqa_v2.zip` and `NOCAP_COCO_ZIP=/path/to/coco2017.zip`, or
- `NOCAP_VQA_DIR=/path/to/vqa_v2` and `NOCAP_COCO_DIR=/path/to/coco2017` for already-extracted folders.

Kaggle is **not** contacted by default. To fall back to Kaggle instead of a local archive, set
`NOCAP_ALLOW_KAGGLEHUB=1` and provide credentials (`~/.kaggle/kaggle.json`, or `KAGGLE_USERNAME` /
`KAGGLE_KEY`).

## 2. Setup on PARAM Shavak (once)

```bash
bash setup_param_env.sh
```

## 3. Submit GPU Training Job

```bash
sbatch train_vqa_uncertainty_classifier.slurm
squeue -u $USER
```

Check logs:

```bash
cat nocap-vqa-uncert-<JOBID>.out
```

## 4. Copy Trained Model Back to Your Local Project

Download `saved_models/uncertainty_classifier/` from PARAM and paste it into:

```text
c:\No Cap AI\saved_models\uncertainty_classifier\
```
