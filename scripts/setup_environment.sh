#!/usr/bin/env bash
# NO-CAP AI — environment setup.
#
# Manually invoked environment setup for PARAM / Linux GPU portals and local
# Conda installations. Never invoked automatically during training jobs.
#
# Responsibilities:
#   1. Activate the selected Conda environment (default: base at /usr/local/miniconda3,
#      or an existing user-owned environment via NOCAP_CONDA_ENV).
#   2. Verify Python and existing PyTorch / Torchvision packages.
#   3. Generate a pip constraints file protecting installed GPU packages so that
#      requirements.txt cannot overwrite a working cluster GPU build.
#   4. Install missing project dependencies (no unrestricted --user installs).
#   5. Run `pip check`.
#   6. Register the dedicated Jupyter kernel (`nocap-ai` by default) and validate
#      that it points to the selected Python executable.
#   7. Print a final environment report.
#
# Usage:
#   bash scripts/setup_environment.sh
#   CONDA_ROOT=/usr/local/miniconda3 NOCAP_CONDA_ENV=base bash scripts/setup_environment.sh
#   NOCAP_CONDA_ENV=nocap-ai NOCAP_CREATE_ENV=1 bash scripts/setup_environment.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

CONDA_ROOT="${CONDA_ROOT:-/usr/local/miniconda3}"
CONDA_ENV="${NOCAP_CONDA_ENV:-base}"
CREATE_ENV="${NOCAP_CREATE_ENV:-0}"
KERNEL_NAME="${NOCAP_KERNEL:-nocap-ai}"
KERNEL_DISPLAY="${NOCAP_KERNEL_DISPLAY:-NO-CAP AI (${KERNEL_NAME})}"
FORCE_TORCH="${NOCAP_FORCE_TORCH_INSTALL:-0}"
ENV_FILE="environment.yml"
REQ_FILE="requirements.txt"

export PYTHONNOUSERSITE=1

log() { printf '[setup] %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

if [[ ! -f "${ENV_FILE}" ]]; then
  log "ERROR: ${ENV_FILE} not found in ${PROJECT_ROOT}"
  exit 1
fi
if [[ ! -f "${REQ_FILE}" ]]; then
  log "ERROR: ${REQ_FILE} not found in ${PROJECT_ROOT}"
  exit 1
fi

# 1. Activate the selected Conda environment when available.
if ! have conda && [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
  # shellcheck source=/dev/null
  source "${CONDA_ROOT}/etc/profile.d/conda.sh"
elif have conda; then
  CONDA_BASE="$(conda info --base 2>/dev/null || true)"
  if [[ -n "${CONDA_BASE}" && -f "${CONDA_BASE}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
  fi
fi

if have conda; then
  log "Conda detected; target environment: ${CONDA_ENV}"
  if conda env list | awk 'NF {print $1}' | grep -qx "${CONDA_ENV}"; then
    conda activate "${CONDA_ENV}"
  elif [[ "${CREATE_ENV}" == "1" ]]; then
    log "Creating Conda environment '${CONDA_ENV}' from ${ENV_FILE}"
    conda env create -n "${CONDA_ENV}" -f "${ENV_FILE}"
    conda activate "${CONDA_ENV}"
  else
    log "ERROR: Conda environment '${CONDA_ENV}' does not exist."
    log "Pass NOCAP_CREATE_ENV=1 or select an existing environment via NOCAP_CONDA_ENV."
    exit 1
  fi
else
  log "conda not found; using active Python interpreter."
fi

PYTHON_BIN="$(command -v python3 || command -v python || true)"
if [[ -z "${PYTHON_BIN}" ]]; then
  log "ERROR: no python interpreter found on PATH."
  exit 1
fi

# 2. Verify Python and writability of the selected environment.
log "Python executable: ${PYTHON_BIN}"
"${PYTHON_BIN}" --version
ENV_SITE="$("${PYTHON_BIN}" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"
if [[ -n "${ENV_SITE}" && ! -w "${ENV_SITE}" ]]; then
  log "ERROR: site-packages '${ENV_SITE}' is not writable by $(id -un)."
  log "Create a user-owned Conda environment on an approved storage location instead of using pip --user:"
  log "  conda create --prefix /path/to/storage/nocap-ai --clone ${CONDA_ENV}"
  exit 1
fi

# 3. Verify existing PyTorch / Torchvision and generate GPU-protection constraints.
mkdir -p "${PROJECT_ROOT}/.cache"
CONSTRAINTS_FILE="${PROJECT_ROOT}/.cache/gpu-constraints.txt"
"${PYTHON_BIN}" - "${CONSTRAINTS_FILE}" <<'PYCODE'
import importlib.metadata as md
import sys
from pathlib import Path

out = Path(sys.argv[1])
protected_prefixes = ("torch", "torchvision", "torchaudio", "triton", "nvidia-", "cuda-")
lines = []
for dist in sorted(md.distributions(), key=lambda d: d.metadata["Name"].lower()):
    name = dist.metadata["Name"]
    lower = name.lower()
    if lower in {"torch", "torchvision", "torchaudio", "triton"} or lower.startswith(protected_prefixes):
        lines.append(f"{name}=={dist.version}")
out.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
print(f"[setup] Protected GPU packages ({len(lines)}): {', '.join(lines) or 'none detected'}")
PYCODE

"${PYTHON_BIN}" - <<'PYCODE'
for pkg in ("torch", "torchvision"):
    try:
        mod = __import__(pkg)
        print(f"[setup] Found {pkg}: {getattr(mod, '__version__', 'unknown')}")
    except Exception as exc:
        print(f"[setup] {pkg} not currently installed ({exc})")
PYCODE

# 4. Install missing project dependencies without replacing protected GPU builds.
log "Installing project requirements from ${REQ_FILE} with GPU constraints"
if [[ -s "${CONSTRAINTS_FILE}" ]]; then
  "${PYTHON_BIN}" -m pip install --no-user -c "${CONSTRAINTS_FILE}" -r "${REQ_FILE}"
else
  "${PYTHON_BIN}" -m pip install --no-user -r "${REQ_FILE}"
fi

if [[ "${FORCE_TORCH}" == "1" ]]; then
  log "NOCAP_FORCE_TORCH_INSTALL=1 -> installing torch/torchvision (explicit operator opt-in)"
  "${PYTHON_BIN}" -m pip install --no-user torch torchvision
fi

# 5. Run pip check.
log "Running pip check"
"${PYTHON_BIN}" -m pip check

# 6. Register dedicated Jupyter kernel and verify executable alignment.
log "Registering Jupyter kernel '${KERNEL_NAME}'"
"${PYTHON_BIN}" -m ipykernel install --user --name "${KERNEL_NAME}" --display-name "${KERNEL_DISPLAY}"

"${PYTHON_BIN}" - "${KERNEL_NAME}" <<'PYCODE'
import sys
from pathlib import Path
from jupyter_client.kernelspec import KernelSpecManager

kernel_name = sys.argv[1]
spec = KernelSpecManager().get_kernel_spec(kernel_name)
kernel_py = Path(spec.argv[0]).resolve()
active_py = Path(sys.executable).resolve()
print(f"[setup] Kernel '{kernel_name}' argv[0]: {kernel_py}")
assert kernel_py == active_py, (
    f"Jupyter kernel '{kernel_name}' points to {kernel_py}, expected {active_py}"
)
print(f"[setup] Jupyter kernel '{kernel_name}' verified.")
PYCODE

# 7. Print environment report.
log "Printing environment report"
"${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/gpu_diagnostics.py"

log "Environment ready."
log "Next command: sbatch slurm/00_environment_and_gpu_check.slurm"
