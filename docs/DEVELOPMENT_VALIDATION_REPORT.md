# NO-CAP AI — Development Validation Report

Generated after completing repository generation and permitted lightweight validation. No computational notebook was executed, no project model was trained, no complete Kaggle dataset was downloaded, and no training metric or benchmark result was fabricated.

## 1. Validation Summary Table

| Component | Validation performed | Status | Remaining limitations |
|---|---|---|---|
| **Core Python (`src/`) & Configs** | `python scripts/validate_project.py` (139/139 `src/` module imports, 10/10 YAML configs, packaging files) | `PASSED` | Runtime behavior with real GPU foundation weights (`Qwen2.5-VL-3B-Instruct`, `Grounding DINO`, `SAM 2`) awaits PARAM execution. |
| **Backend (`backend/`)** | `validate_project.py` (34 FastAPI routes via `app.openapi()`); `tests/integration/test_backend_api.py` (FastAPI `TestClient` startup without trained models, health/GPU endpoints, model readiness, upload MIME/path-traversal validation, `409 model_not_ready` response, background job creation & cancellation, report JSON/Markdown rendering, history, feedback, datasets, research `available=false`, settings) | `PASSED` | Tested with SQLite in temp dir and without trained `saved_models/`; live inference with GPU models pending PARAM training. |
| **Frontend (`frontend/`)** | Structural/route inspection (`App.tsx`, `nav.ts` — 19 pages wired, `package.json` scripts present) | `NOT_RUN` | `frontend/node_modules/` is not installed in this environment (`tsc`, `eslint`, `vite` unavailable locally). Run `npm install && npm run typecheck && npm run lint && npm run build` in `frontend/`. |
| **Notebooks (`notebooks/00..13`)** | `python scripts/validate_notebooks.py` (nbformat JSON validation, `execution_count=null`, empty outputs, Python `ast.parse` on every code cell, 1:1 SLURM mapping across `00..13`) | `PASSED` | Static validation only; notebooks were never executed during project generation. |
| **SLURM Scripts (`slurm/00..13`)** | LF line-ending verification (converted `00` from CRLF to LF; 14/14 LF), embedded `PYCODE` Python AST validation, 1:1 notebook mapping check | `BLOCKED` | `bash -n` could not run inside the Windows sandbox (`WSL bash`: `E_ACCESSDENIED`; Git Bash: `NtCreateDirectoryObject 0xC0000022`). Run `bash -n slurm/*.slurm scripts/setup_environment.sh` on Linux/PARAM before `sbatch`. |
| **Checkpoints & Training Loop** | `python scripts/validate_checkpoints.py`; `tests/unit/test_ml_training_and_checkpoints.py` (atomic save, `last.pt` / `best.pt` / `previous.pt`, `previous.pt` corruption recovery, `ResumeManager` Scenarios A–E, tiny 2-layer synthetic tensor `Trainer` fit + extend + `model.safetensors` finalization, calibration & 5-architecture synthetic forward checks) | `PASSED` | Verified with tiny synthetic fixtures on CPU (`torch 2.10.0+cpu`); real model training pending GPU execution. |
| **Remote Datasets (`coco2017`, `vqa_v2`, `gqa`)** | `tests/unit/test_remote_access.py` (mocked archive-only `StreamingNotSupportedError` checks, capability reports, `BoundedCache` disabled-by-default & LRU eviction, `RetryPolicy` exponential backoff & `429 Retry-After`) | `PASSED` | Mocked tests only; live Kaggle authentication, DNS/HTTPS connectivity from GPU compute nodes, and dataset packaging inspection pending on PARAM (`scripts/check_remote_access.py`). |
| **Local Datasets & Leakage Control** | `tests/unit/test_datasets_and_adapters.py` (synthetic fixture parsing for all 8 adapters, group-based `assign_splits`, counterfactual pair grouping, external benchmark isolation, duplicate hashing, synthetic claim supervision separation) | `PASSED` | Full audit of the local `Data/` folders awaits manual execution of `01_dataset_inventory_and_validation.ipynb` / `scripts/audit_datasets.py`. |
| **Verification Graph, Retrieval & Calibration** | `tests/unit/test_verification_and_retrieval.py` (`ClaimExtractor`, `check_premises` false-premise detection, `box_iou` / `mean_iou` / `dice`, media-scoped `EvidenceStore` / `EvidenceRetriever` excluding ground-truth answers, `EvidenceGraph`, conditional routing & tool-call budgets, full LangGraph `StateGraph` execution with `VerificationDeps()`) | `PASSED` | Foundation model inference calls inside nodes were not run (no downloaded weights). |
| **GPU Compute** | `scripts/gpu_diagnostics.py` (`torch 2.10.0+cpu`, `CUDA available: False`, CPU forward/backward `ok: True`, writable directories verified) | `PENDING_GPU_VALIDATION` | No CUDA GPU on the development host. Run `sbatch slurm/00_environment_and_gpu_check.slurm` on PARAM to verify CUDA compute capability and BF16 support. |
| **Model Training & Benchmarks** | Intentionally not executed | `NOT_RUN` | Manual GPU execution required (`slurm/05..13`). |

## 2. Commands Executed and Observed Outcomes

- `python scripts/validate_project.py` -> `EXIT=0` (`packaging: PASS`, `yaml: PASS 10/10`, `imports: PASS 139/139`, `app: PASS 34 routes`)
- `python scripts/validate_notebooks.py` -> `EXIT=0` (`14/14` notebooks JSON/CLEAN/AST/SLURM `ok`, `run order present: 00..13`, `missing: -`)
- `C:\Users\PCL\AppData\Local\Programs\Python\Python312\python.exe scripts/validate_checkpoints.py` -> `EXIT=0` (`torch available: True`, `5/5` models cleanly reported `absent`)
- `C:\Users\PCL\AppData\Local\Programs\Python\Python312\python.exe -m unittest discover -s tests -t . -v` -> `EXIT=0` (`Ran 28 tests in 10.730s — OK`)
- `C:\Users\PCL\AppData\Local\Programs\Python\Python312\python.exe scripts/gpu_diagnostics.py` -> `EXIT=0` (`torch 2.10.0+cpu`, `CUDA available: False`, CPU forward/backward `ok: True`, all 13 runtime directories writable)
- SLURM static check (`python` LF + embedded `PYCODE` AST check) -> `EXIT=0` (`14/14 LF, embedded Python AST valid`)
- `npm run typecheck / lint / build` -> `NOT_RUN` (`tsc`/`eslint` missing because `frontend/node_modules` is not installed)
- `bash -n slurm/*.slurm scripts/setup_environment.sh` -> `BLOCKED` in Windows sandbox (`E_ACCESSDENIED` / `NtCreateDirectoryObject 0xC0000022`)

## 3. Defects Discovered & Resolved During Validation

1. **`src/data/adapters/base.py` (`iter_paths`)**: `any(ch in pattern for ch in "/*")` matched the `*` in `*.jpg`, preventing recursive globbing (`**/*.jpg`) into nested directories (`val2017/`, `VG_100K/`, `testing/`). Fixed to `("/" in pattern or pattern.startswith("**"))`.
2. **`src/verification/agents/state.py` & `src/verification/agents/graph.py`**: `VerificationState` (a Pydantic `BaseModel`) lacked `to_dict()` / `from_dict()` used by `CompiledGraph.invoke()`, causing LangGraph execution to fall back on every invocation; `_GraphState` also omitted `media_id`, `premise`, `media_understanding`, `limitations`, and `correction_loops`. Added `to_dict`/`from_dict` and the missing typed keys so LangGraph executes directly.
3. **`backend/app/services/media_service.py` (`save_upload`)**: Sanitized `filename` in returned upload descriptors to the safe basename (`Path(...).name`) in addition to the UUID-backed `stored_path`.
4. **`slurm/00_environment_and_gpu_check.slurm`**: Converted from `CRLF` to `LF` line endings so Linux/SLURM executes the shebang cleanly.
5. **`scripts/setup_environment.sh`**: Added `.cache/gpu-constraints.txt` generation to pin pre-installed `torch`/`torchvision`/`nvidia-*` packages, `pip check`, `nocap-ai` Jupyter kernel registration and Python executable alignment check, and final `gpu_diagnostics.py` report output.
