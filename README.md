<div align="center">

# NO-CAP AI

**Agentic Multimodal Hallucination Detection · Counterfactual Visual Grounding · Evidence Verification · Autonomous Self-Correction**

*Truth Beyond Generation — Detect. Verify. Explain. Correct.*

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Backend](https://img.shields.io/badge/Backend-FastAPI-009688)
![Frontend](https://img.shields.io/badge/Frontend-React%20%2B%20TypeScript-3178C6)
![Models](https://img.shields.io/badge/Models-PyTorch-EE4C2C)
![Build](https://img.shields.io/badge/Build-Vite-646CFF)

</div>

---

## 1. Overview & Problem Statement

Modern Vision-Language Models (VLMs) generate fluent descriptions and answers for images and videos, yet frequently introduce **multimodal hallucinations**: nonexistent objects, wrong attributes/colors, miscounts, invented spatial/semantic relationships, fabricated video actions or temporal order, false-premise answers, and invalid segmentation masks.

**NO-CAP AI** acts as an independent verification layer that decomposes candidate responses into atomic claims, verifies them against multiple visual and retrieved evidence sources, quantifies answerability and calibrated uncertainty, classifies hallucination categories, and performs bounded evidence-based self-correction followed by re-verification.

## 2. Highlights

- **22-node agentic verification graph** with per-claim routing (object / attribute / count / spatial / relationship / action / temporal / text / general-semantic).
- **5 custom PyTorch heads** (claim, hallucination, uncertainty, grounding, video), shipped as **trained artifacts** in [`saved_models/`](saved_models).
- **Grounding & segmentation**: open-vocabulary boxes (Grounding DINO) + pixel masks (SAM 2) with a grounding-reliability score.
- **Evidence-based RAG** (media-scoped FAISS / NumPy + hybrid reranking) and **counterfactual** distractor rejection.
- **Graceful degradation**: missing capabilities return `INSUFFICIENT_EVIDENCE` — the pipeline never fabricates predictions, boxes, masks, or metrics, and **never auto-downloads or auto-trains**.
- **Full application**: FastAPI modular monolith + a React/TypeScript workbench (19 workspaces).

## 3. Architecture

```text
React/TS Frontend (19 workspaces, Chrome/Silver Gothic theme)
        │  REST + SSE (/api/*)
        ▼
FastAPI Modular Monolith (backend/app/, SQLite, JobManager)
        │
        ▼
22-Node Agentic Verification Graph (src/verification/agents/)
  ├── Foundation Models (lazy-loaded): Qwen2.5-VL-3B-Instruct, Grounding DINO, SAM 2, CLIP, MiniLM
  ├── Evidence Retrieval (src/retrieval/): media-scoped FAISS/NumPy + reranker
  └── 5 Custom PyTorch Models (src/ml/architectures/):
        1. claim_verifier            (3-class: SUPPORTED / CONTRADICTED / INSUFFICIENT_EVIDENCE)
        2. hallucination_classifier  (15-category multi-label)
        3. uncertainty_classifier    (3-class answerability)
        4. grounding_verifier        (4-class grounding & segmentation reliability)
        5. video_verifier            (Temporal Transformer/GRU + temporal attention)
```

Detailed diagrams and component contracts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 4. Repository Layout

```text
backend/            FastAPI app: API routers, services, database, model loader/registry
frontend/           React + TypeScript + Vite workbench (19 workspaces)
src/
  data/             Dataset adapters + remote (Kaggle) streaming & access policy
  ml/               Architectures, training, features, calibration, evaluation
  retrieval/        Media-scoped evidence store, FAISS/NumPy index, reranker
  verification/     Claims, evidence, taxonomy, report + 22-node agent graph
  utils/            Config, paths, logging, errors, seeding
configs/            YAML config (datasets, models, inference, storage, training/*)
docs/               Architecture, datasets, GPU setup, API, recovery, protocol
notebooks/          00..13 computational notebooks (one per SLURM job)
slurm/              Independent SLURM submission scripts (00..13)
scripts/            Validation, dataset audit, foundation-model prep, diagnostics
tests/              Unit, integration and acceptance tests
saved_models/       Trained model artifacts (COMMITTED — see §9)
checkpoints/        Resumable training state (NOT committed)
```

## 5. Quick Start (run locally)

> Requires **Python 3.12** (`3.13` is not supported) and **Node 18+**.

### Backend (FastAPI)

```bash
# from the repository root
python -m pip install -r requirements.txt
# Windows (PowerShell):  $env:PYTHONPATH="."        | Unix: export PYTHONPATH=.
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- Starts cleanly even before any model is present (returns `409 model_not_ready` until artifacts exist; never auto-trains).
- Interactive API docs: <http://127.0.0.1:8000/docs>; reference: [docs/API.md](docs/API.md).

### Frontend (React + Vite)

```bash
cd frontend
npm install
npm run dev            # http://127.0.0.1:5173
```

The Vite dev server proxies `/api/*` to `http://localhost:8000`. For production checks:

```bash
cd frontend && npm run typecheck && npm run lint && npm run build
```

## 6. Dataset Inventory (8 Mandatory Datasets)

> **The raw datasets are intentionally NOT committed** (tens of GB). Inference runs entirely from [`saved_models/`](saved_models) and never reads the raw data. Populate `Data/` only to retrain or to run the Dataset Intelligence / benchmark pages — see [`Data/README.md`](Data/README.md) and [docs/DATASETS.md](docs/DATASETS.md). Until then `/api/datasets` reports them as `missing`, which is expected and harmless.

| Dataset | Source / Path | Role | Primary Purpose |
|---|---|---|---|
| **COCO 2017** | Remote Kaggle (`snikhilrao/coco-2017`) | Train | Object existence, counting, captions, bbox grounding, segmentation |
| **VQA v2** | Remote Kaggle (`mnhlfuch/vqa-v2`) | Train | Visual QA, yes/no, counting, attributes, ambiguity |
| **GQA** | Remote Kaggle (`ammarmasselhy/gqa-questions`) | Train | Compositional & spatial reasoning, false premises |
| **MSR-VTT** | Local (`Data/MSRVTT`) | Train | Video caption verification, action/event alignment |
| **MSVD-QA** | Local (`Data/MSVD_QA`) | Train | Video QA, action verification, answer consistency |
| **Visual Genome** | Local (`Data/Visual_Genome`) | Train | Objects, attributes, relationships, scene graphs, regions |
| **HalluSegBench** | Local (`Data/hallu_data`) | External Benchmark | Counterfactual object substitution, distractor rejection, mask hallucinations |
| **HallusionBench** | Local (`Data/HallusionBench-main`) | External Benchmark | Visual illusions & language hallucinations |

See [docs/DATASETS.md](docs/DATASETS.md) and [docs/REMOTE_DATA_ACCESS.md](docs/REMOTE_DATA_ACCESS.md).

### Remote Streaming & Kaggle Authentication

- Default mode is `remote.access_mode: strict_streaming` (`configs/datasets.yaml`). Complete raw datasets are **never** silently downloaded.
- If a Kaggle dataset is packaged only as `.zip`/`.tar` archives, `CocoRemoteAccess` / `VqaRemoteAccess` / `GqaRemoteAccess` raise `StreamingNotSupportedError` with instructions for `bounded_cache`, `existing_mount`, or `streaming_mirror`.
- Provide Kaggle credentials via `KAGGLE_USERNAME`/`KAGGLE_KEY` or `~/.kaggle/kaggle.json` (`KAGGLE_CONFIG_DIR`). Never commit or print credentials.
- Probe connectivity on the target node before submitting jobs:

  ```bash
  python scripts/check_remote_access.py --node-context compute
  ```

## 7. PARAM GPU & Conda Environment Setup

1. Transfer the repository to PARAM (preserving `Data/`).
2. Review `.env.example` and `configs/*.yaml`.
3. Run the manual environment setup (protects existing cluster `torch`/`torchvision` via `.cache/gpu-constraints.txt`, runs `pip check`, registers & verifies Jupyter kernel `nocap-ai`):

   ```bash
   CONDA_ROOT=/usr/local/miniconda3 NOCAP_CONDA_ENV=base bash scripts/setup_environment.sh
   ```

   If the shared Conda env is read-only, create a user-owned clone on approved storage first:

   ```bash
   conda create --prefix /path/to/storage/nocap-ai --clone base
   NOCAP_CONDA_ENV=/path/to/storage/nocap-ai bash scripts/setup_environment.sh
   ```

4. Verify GPU compute on a GPU node:

   ```bash
   sbatch slurm/00_environment_and_gpu_check.slurm
   ```

See [docs/GPU_SETUP.md](docs/GPU_SETUP.md) for Blackwell (`sm_120`) checks, FFmpeg, and offline foundation weight staging (`scripts/prepare_foundation_models.py`).

## 8. Notebook & SLURM Execution Order

Every computational notebook (`notebooks/00..13`) has a dedicated SLURM script (`slurm/00..13`). Training jobs are strictly independent (`1` model per SLURM job).

1. **Environment & GPU check**

   ```bash
   sbatch slurm/00_environment_and_gpu_check.slurm
   ```

2. **Dataset preparation** (sequential)

   ```bash
   sbatch slurm/01_dataset_inventory_and_validation.slurm
   sbatch slurm/02_dataset_preprocessing.slurm
   sbatch slurm/03_nocap_bench_construction.slurm
   sbatch slurm/04_feature_extraction_and_caching.slurm
   ```

3. **Independent model training** (submit any subset independently)

   ```bash
   sbatch slurm/05_train_claim_verifier.slurm
   sbatch slurm/06_train_hallucination_classifier.slurm
   sbatch slurm/07_train_uncertainty_classifier.slurm
   sbatch slurm/08_train_grounding_verifier.slurm
   sbatch slurm/09_train_video_verifier.slurm
   ```

4. **Research evaluation & ablations**

   ```bash
   sbatch slurm/10_model_evaluation.slurm
   sbatch slurm/11_hallusionbench_evaluation.slurm
   sbatch slurm/12_hallusegbench_evaluation.slurm
   sbatch slurm/13_research_experiments_and_ablation.slurm
   ```

## 9. Checkpoints & Model Artifacts

- **Checkpoints** (not committed): `checkpoints/<model_id>/` (`last.pt`, `best.pt`, `previous.pt`, `checkpoint_metadata.json`). Atomic write + validation + `previous.pt` fallback + per-model exclusive `filelock`. Resubmitting the same SLURM script automatically resumes (`NOCAP_RESUME=1`), skips completed runs, or extends when `max_epochs` increases. See [docs/CHECKPOINT_RECOVERY.md](docs/CHECKPOINT_RECOVERY.md).
- **Saved deployment artifacts** (committed): `saved_models/<model_id>/` containing `model.safetensors`, `config.json`, `feature_schema.json`, `label_mapping.json`, `preprocessing.json`, `calibration.json`, `metrics.json`, `training_history.json`, `manifest.json`. See [docs/MODEL_ARTIFACTS.md](docs/MODEL_ARTIFACTS.md).
- **Shipped variants (10)** across the 5 architectures:

  | Architecture | `saved_models/` variants |
  |---|---|
  | claim_verifier | `claim_verifier`, `claim_verifier_visual_genome`, `claim_verifier_hallusionbench` |
  | grounding_verifier | `grounding_verifier`, `grounding_verifier_hallu_data` |
  | video_verifier | `video_verifier`, `video_verifier_msrvtt`, `video_verifier_msvd_qa` |
  | hallucination_classifier | `hallucination_classifier` |
  | uncertainty_classifier | `uncertainty_classifier` |

- **Model transfer**: copy `saved_models/` (and optionally `artifacts/research/`, `artifacts/benchmarks/`) to your serving machine.

## 10. Configuration Variables

Key environment variables (see [.env.example](.env.example)):

- `NOCAP_PROJECT_ROOT`, `NOCAP_ARTIFACT_ROOT`, `NOCAP_CACHE_ROOT`
- `CONDA_ROOT`, `NOCAP_CONDA_ENV`, `NOCAP_KERNEL`
- `NOCAP_RESUME` (`1`), `NOCAP_FORCE_RETRAIN` (`0`)
- `NOCAP_ALLOW_MODEL_DOWNLOAD` (`0`), `NOCAP_ALLOW_FULL_DOWNLOAD` (`0`)
- `NOCAP_SEND_MEDIA_TO_EXTERNAL_APIS` (`0`) — opt-in hosted-VLM fallback (media_understanding + object_detector) when local foundation weights are unavailable
- `HF_HOME`, `KAGGLEHUB_CACHE`, `KAGGLE_USERNAME`, `KAGGLE_KEY`
- `NOCAP_BACKEND_HOST`, `NOCAP_BACKEND_PORT`, `NOCAP_DATABASE_URL`, `NOCAP_CORS_ORIGINS`

Config files: `configs/datasets.yaml`, `configs/models.yaml`, `configs/inference.yaml`, `configs/storage.yaml`, `configs/training/*.yaml`.

## 11. Validation, Testing & Known Limitations

- Static checks: `python scripts/validate_project.py`, `python scripts/validate_notebooks.py`, `python scripts/validate_checkpoints.py`
- Unit & integration tests: `pytest` (or `python -m unittest discover -s tests -t . -v`)
- Troubleshooting: [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md)
- Acceptance contract: [tests/acceptance/test_unified_acceptance.py](tests/acceptance/test_unified_acceptance.py), [docs/ACCEPTANCE_TESTS.md](docs/ACCEPTANCE_TESTS.md)
- Known limitations:
  - Local foundation weights (Qwen2.5-VL, Grounding DINO, SAM 2, CLIP) are **not bundled**; they must be staged via `scripts/prepare_foundation_models.py` (or the hosted-VLM fallback enabled). Without them, capabilities degrade honestly to `INSUFFICIENT_EVIDENCE`.
  - The CPU-only host cannot load the 3B VLM (guarded by a pre-flight RAM check), so analyze on the GPU cluster for full fidelity.
  - Notebooks `00..13` / SLURM `00..13` are designed for PARAM cluster execution; live Kaggle streaming, training and benchmark runs happen there.

## 12. License

No license file is currently included. Add a `LICENSE` before redistribution.
