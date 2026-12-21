# NO-CAP AI — Backend REST & SSE API Reference

All routes are served by FastAPI (`backend/app/main.py`) under `/api`.

## 1. Health & Models

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service health & database status |
| `GET` | `/api/health/gpu` | Torch / CUDA / device diagnostic snapshot |
| `GET` | `/api/models` | List manifests for all 5 custom models |
| `GET` | `/api/models/readiness` | Per-model readiness status (`ready`, `state`, missing artifacts) |
| `GET` | `/api/models/{model_id}` | Single model manifest (`404` if unknown) |

## 2. Media Upload

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/upload/image` | Validate MIME/size and store image (`multipart/form-data`) |
| `POST` | `/api/upload/video` | Validate MIME/size and store video (`multipart/form-data`) |
| `GET` | `/api/upload/files/{file_id}` | Serve stored upload |

## 3. Verification, Grounding, Segmentation & Generation

All analysis routes accept `?background=true` to return a `JobStatus` instead of running synchronously. When required model artifacts are missing, they return HTTP `409` with `error_code: "model_not_ready"`.

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/analysis/image` | Full image hallucination verification & correction |
| `POST` | `/api/analysis/video` | Video temporal claim verification & correction |
| `POST` | `/api/verification/claim` | Single-claim verification |
| `POST` | `/api/grounding/analyze` | Open-vocabulary grounding + reliability scoring |
| `POST` | `/api/segmentation/analyze` | Mask generation + reliability scoring |
| `POST` | `/api/counterfactual/analyze` | Original vs. counterfactual image comparison |
| `POST` | `/api/generation/reactive` | Generate → Verify → Correct → Re-verify |
| `POST` | `/api/generation/proactive` | Extract Evidence → Retrieve → Grounded Generate → Verify |

## 4. Background Jobs (SSE)

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/jobs/{job_id}` | Job status snapshot |
| `GET` | `/api/jobs/{job_id}/events` | Server-Sent Events stream (`text/event-stream`) |
| `POST` | `/api/jobs/{job_id}/cancel` | Request job cancellation |

## 5. Datasets, Research, Annotation, History & Settings

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/datasets` | Live dataset discovery across all 8 datasets |
| `GET` | `/api/datasets/audit` | Latest `artifacts/dataset_audit/dataset_inventory.json` (fallback to discovery) |
| `GET` | `/api/datasets/remote-status` | Connectivity & permission probe for COCO 2017, VQA v2, GQA |
| `GET` | `/api/research/metrics` | Aggregated evaluation metrics (`available: false` if unrun) |
| `GET` | `/api/research/benchmarks` | Benchmark comparison artifacts |
| `GET` | `/api/research/ablation` | Ablation study table |
| `GET` | `/api/research/calibration` | Calibration reliability diagnostics |
| `GET` | `/api/annotation/queue` | Human annotation review queue |
| `POST` | `/api/annotation/review` | Submit claim/grounding review decision |
| `POST` | `/api/annotation/temporal` | Submit temporal event boundary annotation |
| `GET` | `/api/history` | Paginated analysis history |
| `GET` | `/api/history/{analysis_id}` | Single stored analysis |
| `POST` | `/api/feedback` | Submit human feedback on an analysis |
| `GET` | `/api/reports/{analysis_id}` | Export report (`?format=json\|markdown\|html`) |
| `GET` | `/api/settings` | Read persisted application settings |
| `PUT` | `/api/settings` | Update persisted application settings |
