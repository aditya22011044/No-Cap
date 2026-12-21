#!/bin/bash -l
#SBATCH --job-name=nocap-vqa-uncert
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --signal=B:USR1@300

set -eo pipefail
trap 'echo "ERROR at line $LINENO" >&2' ERR
umask 077

# ============================================================
# 1. CONDA ENVIRONMENT
# ============================================================

if command -v module >/dev/null 2>&1; then
    module load miniforge3 2>/dev/null || true
fi

if ! command -v conda >/dev/null 2>&1; then
    CONDA_ROOT="${CONDA_ROOT:-/usr/local/miniconda3}"
    source "$CONDA_ROOT/etc/profile.d/conda.sh"
fi

CONDA_ENV="${NOCAP_CONDA_ENV:-nocap-param}"
conda activate "$CONDA_ENV"

set -u
PY="$(command -v python)"

# ============================================================
# 2. PROJECT CONFIGURATION
# ============================================================

ROOT="${NOCAP_PROJECT_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
ROOT="$(cd "$ROOT" && pwd)"

MODEL_ID="uncertainty_classifier"
NOTEBOOK="train_vqa_uncertainty_classifier.ipynb"
KERNEL="${NOCAP_KERNEL:-nocap-ai}"

export NOCAP_PROJECT_ROOT="$ROOT"
export NOCAP_MODEL_ID="$MODEL_ID"
export NOCAP_KERNEL="$KERNEL"

export NOCAP_RESUME="${NOCAP_RESUME:-1}"
export NOCAP_FORCE_RETRAIN="${NOCAP_FORCE_RETRAIN:-0}"
export NOCAP_ALLOW_MODEL_DOWNLOAD="${NOCAP_ALLOW_MODEL_DOWNLOAD:-1}"
export NOCAP_MAX_SAMPLES="${NOCAP_MAX_SAMPLES:-50000}"

# Local zip data is the default. Kaggle downloads are opt-in only.
export NOCAP_ALLOW_KAGGLEHUB="${NOCAP_ALLOW_KAGGLEHUB:-0}"
# Optional explicit archive paths (otherwise auto-detected next to the bundle / in Data/).
export NOCAP_VQA_ZIP="${NOCAP_VQA_ZIP:-}"
export NOCAP_COCO_ZIP="${NOCAP_COCO_ZIP:-}"

export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$HOME/.local/bin:$PATH"

export NOCAP_JOB_ID="${SLURM_JOB_ID:-manual}"

# ============================================================
# 3. PERMANENT MODEL AND CHECKPOINT STORAGE
# ============================================================

export NOCAP_ARTIFACT_ROOT="${NOCAP_ARTIFACT_ROOT:-$ROOT}"

export NOCAP_CHECKPOINT_DIR="$NOCAP_ARTIFACT_ROOT/checkpoints/$MODEL_ID"

export NOCAP_MODEL_DIR="$NOCAP_ARTIFACT_ROOT/saved_models/$MODEL_ID"

export NOCAP_STOP_FILE="$NOCAP_CHECKPOINT_DIR/stop-${NOCAP_JOB_ID}.request"

EXECUTED_DIR="$ROOT/executed/$MODEL_ID"

mkdir -p \
    "$NOCAP_CHECKPOINT_DIR" \
    "$NOCAP_MODEL_DIR" \
    "$EXECUTED_DIR"

rm -f "$NOCAP_STOP_FILE"

# ============================================================
# 4. TEMPORARY DATASET AND CACHE STORAGE
# ============================================================

# Use only administrator-approved temporary storage.
# Same approach as the Shinigami project.

export SCRATCH_ROOT="${NOCAP_SCRATCH:-/tmp/$USER/nocap}"

export NOCAP_CACHE_ROOT="$SCRATCH_ROOT"
export KAGGLEHUB_CACHE="$SCRATCH_ROOT/kagglehub"
export HF_HOME="$SCRATCH_ROOT/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TORCH_HOME="$SCRATCH_ROOT/torch"
export XDG_CACHE_HOME="$SCRATCH_ROOT/xdg_cache"
export TMPDIR="$SCRATCH_ROOT/tmp"
export TMP="$TMPDIR"
export TEMP="$TMPDIR"

mkdir -p \
    "$KAGGLEHUB_CACHE" \
    "$HF_HOME" \
    "$HF_HUB_CACHE" \
    "$HF_DATASETS_CACHE" \
    "$TORCH_HOME" \
    "$XDG_CACHE_HOME" \
    "$TMPDIR"

# ============================================================
# 5. GRACEFUL STOP AND RESUME
# ============================================================

request_stop() {
    echo "Graceful stop requested at $(date)"
    touch "$NOCAP_STOP_FILE"
}

trap request_stop USR1 TERM INT

# ============================================================
# 6. JOB INFORMATION
# ============================================================

echo "=============================================="
echo "NO-CAP AI - VQA V2 UNCERTAINTY CLASSIFIER"
echo "=============================================="
echo "Job ID:       $NOCAP_JOB_ID"
echo "Node:         $(hostname)"
echo "Start time:   $(date)"
echo "Conda env:    $CONDA_ENV"
echo "Python:       $PY"
echo "Project root: $ROOT"
echo "Scratch:      $SCRATCH_ROOT"
echo "Max samples:  $NOCAP_MAX_SAMPLES"
echo "Resume:       $NOCAP_RESUME"
echo "Data mode:    local zip (kagglehub=${NOCAP_ALLOW_KAGGLEHUB})"
echo "VQA zip:      ${NOCAP_VQA_ZIP:-auto-detect}"
echo "COCO zip:     ${NOCAP_COCO_ZIP:-auto-detect}"
echo "Checkpoints:  $NOCAP_CHECKPOINT_DIR"
echo "Saved models: $NOCAP_MODEL_DIR"
echo "=============================================="

# ============================================================
# 7. STORAGE VALIDATION
# ============================================================

echo "===== TEMPORARY STORAGE ====="
df -h "$SCRATCH_ROOT"

echo "===== PERMANENT STORAGE ====="
df -h "$ROOT"

echo "===== USER QUOTA ====="
quota -s || true

AVAILABLE_KB=$(df -Pk "$SCRATCH_ROOT" | awk 'NR==2 {print $4}')

# Require 60 GiB of free temporary storage by default.
MIN_FREE_GIB="${NOCAP_MIN_FREE_GIB:-60}"
REQUIRED_KB=$((MIN_FREE_GIB * 1024 * 1024))

if [ "$AVAILABLE_KB" -lt "$REQUIRED_KB" ]; then
    echo "ERROR: Less than $MIN_FREE_GIB GiB free scratch space." >&2
    echo "Select a larger administrator-approved scratch directory." >&2
    exit 1
fi

echo "Scratch storage check passed."

# ============================================================
# 8. NOTEBOOK AND CHECKPOINT VALIDATION
# ============================================================

cd "$ROOT"

if [ ! -f "$ROOT/$NOTEBOOK" ]; then
    echo "ERROR: Training notebook not found." >&2
    exit 1
fi

echo "===== EXISTING CHECKPOINTS ====="

if [ -n "$(find "$NOCAP_CHECKPOINT_DIR" -type f -print -quit)" ]; then
    echo "Existing checkpoint files found."
    ls -lah "$NOCAP_CHECKPOINT_DIR"
    echo "Notebook will control training resumption."
else
    echo "No checkpoint found. Training will start fresh."
fi

# ============================================================
# 8b. LOCAL DATA (ZIP) PREFLIGHT
# ============================================================

echo "===== LOCAL DATASET ARCHIVES ====="

if [ -n "$NOCAP_VQA_ZIP" ]; then
    if [ -f "$NOCAP_VQA_ZIP" ]; then
        echo "VQA archive (env): $NOCAP_VQA_ZIP"
    else
        echo "WARNING: NOCAP_VQA_ZIP set but file not found: $NOCAP_VQA_ZIP" >&2
    fi
fi

found_vqa="$(find "$ROOT" "$ROOT/../Data" "$ROOT/Data" -maxdepth 2 -type f -iname '*vqa*.zip' 2>/dev/null | grep -v 'model_param' | head -n 1 || true)"
if [ -n "$found_vqa" ]; then
    echo "VQA archive (auto): $found_vqa"
else
    echo "VQA archive (auto): none detected (expecting NOCAP_VQA_ZIP or Data/vqa_v2)."
fi

found_coco="$(find "$ROOT" "$ROOT/../Data" "$ROOT/Data" -maxdepth 2 -type f -iname '*coco*.zip' 2>/dev/null | head -n 1 || true)"
if [ -n "$found_coco" ]; then
    echo "COCO archive (auto): $found_coco"
else
    echo "COCO archive (auto): none detected."
fi

# ============================================================
# 9. GPU AND DEPENDENCY VALIDATION
# ============================================================

nvidia-smi

"$PY" - <<'PYTHON'
import os
import sys
import torch
import torchvision
import numpy
import pandas
import nbformat
import nbclient
import ipykernel
import safetensors
import sklearn
import PIL

print("Python:", sys.executable)
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

assert torch.cuda.is_available(), "CUDA unavailable"

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

x = torch.randn(
    512, 512,
    device="cuda",
    requires_grad=True
)

(x @ x).mean().backward()
torch.cuda.synchronize()

print("GPU forward/backward check passed.")

# kagglehub is optional: local zip data is the default path.
try:
    import kagglehub
    print("kagglehub:", getattr(kagglehub, "__version__", "installed"))
except ImportError:
    print("kagglehub: not installed (local zip data mode)")

print("Kaggle cache:", os.environ.get("KAGGLEHUB_CACHE", "n/a"))
print("Hugging Face cache:", os.environ.get("HF_HOME", "n/a"))
print("Temporary directory:", os.environ.get("TMPDIR", "n/a"))

print("All dependency checks passed.")
PYTHON

# ============================================================
# 10. JUPYTER KERNEL CONFIGURATION
# ============================================================

"$PY" -m ipykernel install \
    --user \
    --name "$KERNEL" \
    --display-name "Python (NO-CAP GPU)"

echo "Jupyter kernel configured: $KERNEL"

# ============================================================
# 11. CREATE SCRATCH NOTEBOOK
# ============================================================

RUN_NB="$SCRATCH_ROOT/VQA_Uncertainty_Classifier_${NOCAP_JOB_ID}.ipynb"

cp "$ROOT/$NOTEBOOK" "$RUN_NB"

echo "Scratch notebook created: $RUN_NB"
echo "Original notebook remains unchanged."

# ============================================================
# 12. EXECUTE TRAINING NOTEBOOK
# ============================================================

echo "=============================================="
echo "START VQA DATA PREPARATION AND TRAINING"
echo "$(date)"
echo "=============================================="

"$PY" - "$RUN_NB" "$ROOT" "$EXECUTED_DIR" <<'PYTHON' &
import os
import sys
import nbformat
from pathlib import Path
from nbclient import NotebookClient

notebook_path = Path(sys.argv[1])
workdir = Path(sys.argv[2])
executed_dir = Path(sys.argv[3])

job_id = os.environ["NOCAP_JOB_ID"]
kernel = os.environ["NOCAP_KERNEL"]

nb = nbformat.read(notebook_path, as_version=4)

output_path = executed_dir / f"uncertainty_classifier-{job_id}.ipynb"
failed_path = executed_dir / f"uncertainty_classifier-{job_id}.failed.ipynb"

def cell_start(cell, cell_index, **kwargs):
    print(f"START CELL {cell_index}", flush=True)

def cell_complete(cell, cell_index, **kwargs):
    print(f"COMPLETED CELL {cell_index}", flush=True)

client = NotebookClient(
    nb,
    timeout=None,
    kernel_name=kernel,
    resources={
        "metadata": {
            "path": str(workdir)
        }
    },
    on_cell_start=cell_start,
    on_cell_executed=cell_complete
)

try:
    client.execute()

except Exception:
    print("Notebook execution failed.", flush=True)

    try:
        nbformat.write(nb, failed_path)
        print("Failed notebook saved:", failed_path, flush=True)
    except Exception as save_error:
        print("Could not save failed notebook:", save_error, flush=True)

    raise

nbformat.write(nb, output_path)

print("Executed notebook saved:", output_path, flush=True)
PYTHON

NB_PID=$!

# Wait for notebook while allowing graceful-stop signals.

set +e

while true; do
    wait "$NB_PID"
    STATUS=$?

    if kill -0 "$NB_PID" 2>/dev/null; then
        continue
    fi

    break
done

set -e

if [ "$STATUS" -ne 0 ]; then
    echo "Notebook failed with exit code $STATUS" >&2
    echo "Checkpoints preserved in: $NOCAP_CHECKPOINT_DIR"
    echo "Dataset cache preserved in: $SCRATCH_ROOT"
    exit "$STATUS"
fi

# ============================================================
# 13. VERIFY FINAL TRAINED MODEL
# ============================================================

echo "===== VERIFYING MODEL ARTIFACTS ====="

if [ -f "$NOCAP_STOP_FILE" ]; then
    echo "Graceful stop was requested."
    echo "Checking whether training completed or was interrupted."
fi

"$PY" -m src.ml.training.artifact_manager \
    --model-id "$MODEL_ID" \
    --artifact-root "$NOCAP_ARTIFACT_ROOT/saved_models" \
    --verify-completion

# ============================================================
# 14. FINAL STORAGE AND MODEL INFORMATION
# ============================================================

echo "===== SAVED MODEL FILES ====="
ls -lah "$NOCAP_MODEL_DIR"

echo "===== CHECKPOINT FILES ====="
ls -lah "$NOCAP_CHECKPOINT_DIR"

echo "===== STORAGE USAGE ====="
du -sh "$KAGGLEHUB_CACHE" || true
du -sh "$HF_HOME" || true
du -sh "$NOCAP_MODEL_DIR" || true
du -sh "$NOCAP_CHECKPOINT_DIR" || true

quota -s || true

echo "=============================================="
echo "MODEL TRAINING COMPLETED SUCCESSFULLY"
echo "Final model: $NOCAP_MODEL_DIR"
echo "Checkpoints: $NOCAP_CHECKPOINT_DIR"
echo "Dataset cache: $SCRATCH_ROOT"
echo "Finished at: $(date)"
echo "=============================================="
