# NO-CAP AI — PARAM GPU & Conda Setup Guide

## 1. Protecting Cluster GPU Builds

On PARAM / Shavak GPU portals (for example with NVIDIA Blackwell GPUs / compute capability `12.0`), the pre-installed PyTorch and Torchvision builds in Conda (`/usr/local/miniconda3`, environment `base`, or a cluster module) are compiled specifically for the cluster CUDA runtime.

- `requirements.txt` **intentionally omits `torch` and `torchvision`** so `pip install -r requirements.txt` cannot accidentally overwrite a GPU-enabled build with a CPU or incompatible wheel.
- `scripts/setup_environment.sh` generates `.cache/gpu-constraints.txt` pinning any already-installed `torch*`, `triton`, and `nvidia-*` / `cuda-*` packages before running `pip install`.

## 2. Manual Environment Setup

Run on the cluster (login or interactive node with environment write access):

```bash
CONDA_ROOT=/usr/local/miniconda3 NOCAP_CONDA_ENV=base bash scripts/setup_environment.sh
```

If `base` is read-only, clone or create a user-owned Conda environment on approved storage:

```bash
conda create --prefix /path/to/storage/nocap-ai --clone base
NOCAP_CONDA_ENV=/path/to/storage/nocap-ai bash scripts/setup_environment.sh
```

`setup_environment.sh` performs:
1. Conda activation and site-packages writability check.
2. Generation of `.cache/gpu-constraints.txt` protecting installed GPU wheels.
3. Dependency installation from `requirements.txt` (`--no-user`).
4. `pip check` validation.
5. Registration and executable-path verification of the `nocap-ai` Jupyter kernel.
6. System diagnostic printout via `scripts/gpu_diagnostics.py`.

## 3. System Dependencies & Foundation Weights

- **FFmpeg**: `av` (PyAV) is listed in `requirements.txt`; ensure the system `ffmpeg` libraries/binary are available via cluster module (`module load ffmpeg`) or Conda (`conda install -c conda-forge ffmpeg`) if decoding arbitrary video containers.
- **SAM 2 & Grounding DINO**: Configured in `configs/models.yaml` (`IDEA-Research/grounding-dino-tiny`, `facebook/sam2-hiera-tiny`) and loaded lazily via `transformers` / optional packages in `requirements-optional.txt`.
- **Pre-staging foundation weights** (optional, on a node with network access when compute nodes are offline):

```bash
python scripts/prepare_foundation_models.py
```

## 4. GPU Compute Verification

Submit the environment check job to verify actual CUDA forward/backward execution on a GPU compute node (not just `torch.cuda.is_available()`):

```bash
sbatch slurm/00_environment_and_gpu_check.slurm
```

If the cluster PyTorch build lacks support for the node's GPU architecture (e.g., `sm_120` missing from `torch.cuda.get_arch_list()`), the script halts before training and reports the GPU architecture, PyTorch version, and CUDA runtime so you can load the appropriate cluster PyTorch/CUDA module.
