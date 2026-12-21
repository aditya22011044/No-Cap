#!/usr/bin/env bash
# Setup environment on PARAM Shavak for vqa_model_param (uncertainty_classifier).
# Follows PARAM Shavak User Manual 1 (Miniforge3) & Manual 3 (Shared Model Library).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

CONDA_ENV="${NOCAP_CONDA_ENV:-nocap-param}"
KERNEL_NAME="${NOCAP_KERNEL:-nocap-ai}"
PREFETCH_ENCODERS="${PREFETCH_ENCODERS:-1}"

if command -v module >/dev/null 2>&1; then
  module load miniforge3 2>/dev/null || true
fi
if ! command -v conda >/dev/null 2>&1; then
  CONDA_ROOT="${CONDA_ROOT:-/usr/local/miniconda3}"
  if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
  fi
fi

if command -v conda >/dev/null 2>&1; then
  if ! conda env list | awk 'NF {print $1}' | grep -qx "${CONDA_ENV}"; then
    echo "[setup] Creating conda env '${CONDA_ENV}' (python=3.12)..."
    conda create -n "${CONDA_ENV}" python=3.12 -y
  fi
  conda activate "${CONDA_ENV}"
fi

PY="$(command -v python3 || command -v python)"
echo "[setup] Python: ${PY}"
"${PY}" --version

if ! "${PY}" -c "import torch, torchvision" >/dev/null 2>&1; then
  echo "[setup] Installing PyTorch & Torchvision (CUDA 12.8+/13.0 Blackwell compatible)..."
  "${PY}" -m pip install --no-user torch torchvision
fi

mkdir -p .cache
CONSTRAINTS=".cache/gpu-constraints.txt"
"${PY}" - "${CONSTRAINTS}" <<'PYCODE'
import importlib.metadata as md, sys
from pathlib import Path
lines = []
for d in md.distributions():
    name = d.metadata["Name"]
    low = name.lower()
    if low in {"torch", "torchvision", "torchaudio", "triton"} or low.startswith(("nvidia-", "cuda-")):
        lines.append(f"{name}=={d.version}")
Path(sys.argv[1]).write_text("\n".join(sorted(lines)) + ("\n" if lines else ""), encoding="utf-8")
print("[setup] Protected GPU packages:", lines)
PYCODE

if [[ -s "${CONSTRAINTS}" ]]; then
  "${PY}" -m pip install --no-user -c "${CONSTRAINTS}" -r requirements.txt
else
  "${PY}" -m pip install --no-user -r requirements.txt
fi
"${PY}" -m pip check

"${PY}" -m ipykernel install --user --name "${KERNEL_NAME}" --display-name "NO-CAP AI (${KERNEL_NAME})"

if [[ "${PREFETCH_ENCODERS}" == "1" ]]; then
  export HF_HOME="${HF_HOME:-${SCRIPT_DIR}/.cache/huggingface}"
  "${PY}" - <<'PYCODE'
from huggingface_hub import snapshot_download
for repo in ("openai/clip-vit-base-patch32", "sentence-transformers/all-MiniLM-L6-v2"):
    try:
        path = snapshot_download(repo)
        print(f"[setup] Cached encoder {repo} -> {path}")
    except Exception as exc:
        print(f"[setup] Warning: could not pre-cache {repo} ({exc}); will retry or use /home/shared/models/")
PYCODE
fi

echo "[setup] Done! Place your dataset zip (vqa_v2.zip, optional coco2017.zip) next to this"
echo "        folder or under Data/, then: sbatch train_vqa_uncertainty_classifier.slurm"
