# NO-CAP AI — Frontend

A research workstation for **agentic multimodal hallucination detection**. This is
the React single-page application that drives the NO-CAP AI backend: uploading
media, running verification / grounding / segmentation analyses, exploring the
claim–evidence graph, reviewing research artifacts and curating annotations.

> The interface is designed as a futuristic AI research laboratory: a
> monochromatic, metallic foundation with thin borders, restrained accents and
> subtle motion. It **never fabricates data** — any artifact the backend has not
> produced is rendered as *Not Evaluated*.

---

## Stack

| Concern            | Choice                                             |
| ------------------ | -------------------------------------------------- |
| Framework          | React 18 + TypeScript + Vite 5                     |
| Styling            | Tailwind CSS (CSS-variable driven, dual theme)     |
| Components         | Hand-written shadcn-style primitives               |
| Animation          | Framer Motion                                      |
| Icons              | lucide-react                                       |
| Charts             | Recharts                                           |
| Server state       | TanStack Query v5                                  |
| Client state       | Zustand (theme / analysis / settings)              |
| Routing            | React Router v6                                    |
| Media overlays     | SVG / Canvas                                        |

---

## Prerequisites

- Node.js 18+ and npm
- The NO-CAP AI backend running (FastAPI / Uvicorn) on `http://localhost:8000`

---

## Getting started

```powershell
# from the frontend directory
cd "c:\No Cap AI\frontend"

# install dependencies
npm install

# start the dev server (http://127.0.0.1:5173)
npm run dev
```

The Vite dev server proxies all `/api/*` requests to `http://localhost:8000`, so
the SPA can call same-origin paths and Server-Sent Events stream correctly.

### Other scripts

```powershell
npm run typecheck   # tsc --noEmit
npm run lint        # eslint "src/**/*.{ts,tsx}"
npm run build       # typecheck + production build to dist/
npm run preview     # serve the production build
```

### Backend base URL

By default requests go to the Vite proxy (`/api → http://localhost:8000`). To
point the SPA at a different backend:

- set `VITE_API_BASE_URL` in a local `.env` file, **or**
- edit the base URL in **Settings → Connection** (persisted to `localStorage` and,
  on Save, to the backend).

---

## Pages

Navigation is grouped as **Workspaces · Data · Research · System**.

**Workspaces**

- **Command Centre** (`/`) — readiness, dataset/GPU status and recent analyses.
- **Image Intelligence** (`/image`) — three-panel image verification with overlays.
- **Video Intelligence** (`/video`) — video verification with timestamp-linked evidence.
- **Claim Verification** (`/claim`) — verify a single claim against media.
- **Visual Grounding** (`/grounding`) — grounding boxes, scores, distractor warnings.
- **Segmentation Intelligence** (`/segmentation`) — segmentation masks and reliability.
- **Counterfactual Lab** (`/counterfactual`) — original vs. counterfactual comparison.
- **Uncertainty Lab** (`/uncertainty`) — answerability, coverage, abstention.
- **Stress Testing Lab** (`/stress`) — transformation/severity stress tests.
- **Hallucination Prevention** (`/prevention`) — reactive vs. proactive pipelines.
- **Evidence Explorer** (`/evidence`) — claim–evidence graph of a stored analysis.

**Data**

- **Dataset Intelligence** (`/datasets`) — catalogue, audit and remote-source status.
- **Annotation Studio** (`/annotation`) — review, correction, temporal annotation.

**Research**

- **Research Lab** (`/research`) — comparisons, matrices, curves, ablations, latency.
- **HallusionBench** (`/hallusionbench`) — benchmark + dataset readiness.
- **HalluSegBench** (`/hallusegbench`) — counterfactual segmentation benchmark.

**System**

- **Model Registry** (`/models`) — artifact state, checkpoints, manual SLURM commands.
- **Analysis History** (`/history`) — browse every stored analysis.
- **Settings** (`/settings`) — connection, thresholds and annotation preferences.

---

## Project structure

```text
frontend/
├── index.html
├── package.json
├── vite.config.ts            # /api → localhost:8000 proxy
├── tailwind.config.ts
├── postcss.config.js
├── tsconfig.json / tsconfig.node.json
├── .eslintrc.cjs
└── src/
    ├── main.tsx              # React root + providers
    ├── App.tsx               # routes for all 19 pages
    ├── index.css             # theme tokens (Chrome / Silver Gothic)
    ├── lib/
    │   ├── api.ts            # typed API client + ApiError
    │   ├── utils.ts          # cn, formatters, verdict labels
    │   ├── queryClient.ts    # TanStack Query client + query keys
    │   └── analysis.ts       # sync-or-job analysis resolver
    ├── store/                # zustand: theme, analysis, settings
    ├── hooks/                # useHealth, useModels, useDatasets, useResearch, useAnalysisJob
    ├── types/                # TS mirrors of the Python/Pydantic contracts
    ├── components/
    │   ├── ui/               # shadcn-style primitives (~19)
    │   ├── layout/           # AppShell, Sidebar, Topbar, CommandPalette
    │   ├── charts/           # 8 scientific charts + ChartFrame / NotEvaluated
    │   ├── media/            # ImageCanvas, VideoPlayer, thumbnails, overlays
    │   ├── evidence/         # results panel, claim/evidence views, graph
    │   └── common/           # PageHeader, QueryState, EmptyState, MetricCard, FormControls
    └── pages/                # 19 pages + NotFound
```

---

## Conventions and guarantees

- **No fabricated data.** Charts render a *Not Evaluated* state via `ChartFrame`
  when artifacts are absent; comparison tables show `—` for missing values.
- **Verdicts are never colour-only.** `StatusBadge` / `VerdictBadge` always pair an
  icon and a text label (green = Supported, red = Contradicted, amber =
  Insufficient Evidence, grey = unavailable).
- **Model-not-ready is surfaced, not hidden.** The API client raises a structured
  `ApiError` (with `isNotReady`); pages show an explicit unavailable state instead
  of inventing boxes, masks or scores.
- **No automatic training.** The Model Registry only displays state and the manual
  SLURM command — training is never submitted from the frontend.
- **Annotations are saved separately.** Feedback never triggers automatic retraining.

---

## Assumptions

- The backend exposes the endpoints consumed in `src/lib/api.ts`
  (health, models, datasets, research, annotation, history, settings, analysis).
- Responses may be either bare payloads or wrapped in `{ items / models / datasets }`
  envelopes; the client normalises both tolerantly.
- Analysis endpoints may return either a synchronous result or a job descriptor;
  `resolveAnalysis` / `runAnalysis` bridge polling and SSE for both.
- Backend values are trusted as-is; `null` means "not produced yet" and is shown as
  *Not Evaluated* / `—` rather than being defaulted to a guess.
