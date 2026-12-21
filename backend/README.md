# NO-CAP AI — Backend

FastAPI + Uvicorn modular monolith exposing the verification pipeline over
HTTP and Server-Sent Events. The backend is a thin surface over the `src`
packages: it never trains models and never fabricates predictions.

## Run

From the **project root** (`c:\No Cap AI`):

```powershell
# Make the project root importable as the `src` / `backend` packages.
$env:PYTHONPATH = "."
# Optional: pin the root explicitly.
$env:NOCAP_PROJECT_ROOT = (Get-Location).Path

uvicorn backend.app.main:app --reload --port 8000
```

OpenAPI docs: <http://127.0.0.1:8000/docs>. The frontend expects the API under
`/api` (Vite dev proxies `/api` to this server).

### Minimal import check

```powershell
$env:PYTHONPATH = "."
python -c "from backend.app.main import create_app; app=create_app(); print([r.path for r in app.routes][:5])"
```

## Configuration

Layered, lowest to highest precedence:

1. Defaults in `backend/app/config.py`.
2. `configs/inference.yaml` (`runtime`, `uploads`, `security`, ...).
3. `NOCAP_*` environment variables (see `.env.example`).

| Variable | Meaning |
| --- | --- |
| `NOCAP_PROJECT_ROOT` | Absolute project root (defaults to the repo containing `src`). |
| `NOCAP_BACKEND_HOST` / `NOCAP_BACKEND_PORT` | Bind address/port. |
| `NOCAP_DATABASE_URL` | SQLAlchemy URL (default `sqlite:///artifacts/nocap.db`). |
| `NOCAP_CACHE_ROOT` | Runtime scratch root (uploads live in `<cache>/uploads`). |
| `NOCAP_LOG_LEVEL` | Logging level (default `INFO`). |
| `NOCAP_CORS_ORIGINS` | Comma-separated allowed origins (overrides `inference.yaml`). |

## Optional dependencies

The app **imports and starts** with only the packages in `requirements.txt`.
`torch` (inference) and `sqlalchemy` (persistence) are loaded lazily:

* No `torch` / missing weights → analysis endpoints return `409 model_not_ready`.
* No `sqlalchemy` → persistence endpoints return `501 dependency_error`
  (health, models, datasets, research, uploads still work).

## Jobs & SSE

Long-running analyses run as in-process background jobs:

1. `POST /api/analysis/image` (or `/video`, `/verification/claim`, ...) returns
   a `JobStatus` with a `job_id`.
2. `GET /api/jobs/{job_id}` polls status/result.
3. `GET /api/jobs/{job_id}/events` streams SSE events
   (`queued` → `started` → `stage` → `completed`/`error`).
4. `POST /api/jobs/{job_id}/cancel` requests cancellation.
