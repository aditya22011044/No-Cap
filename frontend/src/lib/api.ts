import type {
  AblationData,
  AblationRow,
  AgentTraceStep,
  AnalysisResponse,
  AnalysisSummary,
  AnnotationItem,
  AnnotationQueueResponse,
  AnnotationReviewPayload,
  AnnotationTask,
  AppSettings,
  BenchmarksData,
  BenchmarkResult,
  BoundingBox,
  CalibrationData,
  Claim,
  ClaimVerificationRequest,
  CorrectedResponse,
  CounterfactualRequest,
  DatasetStatus,
  DatasetsResponse,
  EvidenceRecord,
  EvidenceType,
  FeedbackPayload,
  GenerationRequest,
  GpuHealth,
  GroundingRequest,
  HealthResponse,
  HistoryDetail,
  HistoryItem,
  HistoryResponse,
  ImageAnalysisRequest,
  JobStatus,
  MaskOverlay,
  ModelManifest,
  ModelReadiness,
  ModelsResponse,
  ReadinessResponse,
  RemoteDatasetStatus,
  RemoteStatusResponse,
  ResearchMetrics,
  Reverification,
  SegmentationRequest,
  SkippedModel,
  TemporalAnnotationPayload,
  UncertaintyInfo,
  UploadResponse,
  VideoAnalysisRequest,
  Verdict,
} from "@/types";

/* -------------------------------------------------------------------------- */
/* Base URL resolution                                                         */
/* -------------------------------------------------------------------------- */

const STORAGE_KEY = "nocap.backend_base_url";

let runtimeBaseUrl: string | null = null;

/** Called by the settings store so requests honour the configured backend URL. */
export function setApiBaseUrl(url: string | null): void {
  runtimeBaseUrl = url && url.trim().length > 0 ? url.replace(/\/+$/, "") : null;
}

export function resolveBaseUrl(): string {
  if (runtimeBaseUrl) return runtimeBaseUrl;
  try {
    const stored = window.localStorage.getItem(STORAGE_KEY);
    if (stored && stored.trim().length > 0) return stored.replace(/\/+$/, "");
  } catch {
    /* localStorage unavailable — fall through to env/default */
  }
  return import.meta.env.VITE_API_BASE_URL ?? "/api";
}

export { STORAGE_KEY as API_BASE_URL_STORAGE_KEY };

/* -------------------------------------------------------------------------- */
/* Error type                                                                  */
/* -------------------------------------------------------------------------- */

export interface StructuredError {
  status: number;
  code: string;
  message: string;
  detail?: unknown;
}

export class ApiError extends Error implements StructuredError {
  readonly status: number;
  readonly code: string;
  readonly detail?: unknown;

  constructor({ status, code, message, detail }: StructuredError) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.detail = detail;
  }

  /** True when the backend reported that a required model/artifact is missing. */
  get isNotReady(): boolean {
    return this.status === 409 || this.status === 503 || this.code === "MODEL_NOT_READY";
  }
}

function parseErrorMessage(status: number, body: unknown): StructuredError {
  let message = `Request failed (${status})`;
  let code = `HTTP_${status}`;
  const detail: unknown = body;

  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record.detail === "string") {
      message = record.detail;
    } else if (Array.isArray(record.detail) && record.detail.length > 0) {
      const first = record.detail[0] as Record<string, unknown>;
      message = typeof first?.msg === "string" ? first.msg : message;
    } else if (typeof record.message === "string") {
      message = record.message;
    } else if (typeof record.error === "string") {
      message = record.error;
    }
    if (typeof record.code === "string") code = record.code;
    if (typeof record.error_code === "string") code = record.error_code;
    if (typeof record.status === "string") code = record.status;
  }
  return { status, code, message, detail };
}

/* -------------------------------------------------------------------------- */
/* Core request helper                                                         */
/* -------------------------------------------------------------------------- */

interface RequestOptions {
  method?: "GET" | "POST" | "PUT" | "PATCH" | "DELETE";
  body?: unknown;
  signal?: AbortSignal;
  /** When true, send FormData directly (never JSON-encode). */
  form?: FormData;
  headers?: Record<string, string>;
  /** Query string parameters. */
  query?: Record<string, string | number | boolean | undefined | null>;
}

function buildUrl(path: string, query?: RequestOptions["query"]): string {
  const base = resolveBaseUrl();
  const url = `${base}${path.startsWith("/") ? path : `/${path}`}`;
  if (!query) return url;
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value !== undefined && value !== null) params.append(key, String(value));
  }
  const qs = params.toString();
  return qs ? `${url}?${qs}` : url;
}

async function request<T>(path: string, options: RequestOptions = {}): Promise<T> {
  const { method = "GET", body, signal, form, headers, query } = options;
  const init: RequestInit = { method, signal, headers: { Accept: "application/json", ...headers } };

  if (form) {
    init.body = form;
  } else if (body !== undefined) {
    init.body = JSON.stringify(body);
    (init.headers as Record<string, string>)["Content-Type"] = "application/json";
  }

  let response: Response;
  try {
    response = await fetch(buildUrl(path, query), init);
  } catch (networkError) {
    throw new ApiError({
      status: 0,
      code: "NETWORK_ERROR",
      message:
        "Cannot reach the NO-CAP AI backend. Verify the backend base URL in Settings.",
      detail: networkError,
    });
  }

  const text = await response.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = text;
    }
  }

  if (!response.ok) {
    throw new ApiError(parseErrorMessage(response.status, parsed));
  }

  return parsed as T;
}

/* -------------------------------------------------------------------------- */
/* Response normalisers (tolerant of wrapped vs. bare payloads)               */
/* -------------------------------------------------------------------------- */

function asArray<T>(value: unknown, key: string): T[] {
  if (Array.isArray(value)) return value as T[];
  if (value && typeof value === "object") {
    const record = value as Record<string, unknown>;
    if (Array.isArray(record[key])) return record[key] as T[];
    // A registry-style dict: { model_id: manifest }
    const values = Object.values(record);
    if (values.length > 0 && values.every((v) => v && typeof v === "object")) {
      return values as T[];
    }
  }
  return [];
}

function normaliseModels(payload: unknown): ModelsResponse {
  return { models: asArray<ModelManifest>(payload, "models") };
}

function normaliseReadiness(payload: unknown): ReadinessResponse {
  const raw = asArray<Record<string, unknown>>(payload, "models");
  const models: ModelReadiness[] = raw.map((entry) => ({
    model_id: String(entry.model_id ?? entry.id ?? "unknown"),
    ready: Boolean(entry.ready ?? entry.is_ready ?? false),
    state: (entry.state as ModelReadiness["state"]) ?? "NOT_PREPARED",
    detail: (entry.detail as string) ?? null,
    missing_dependencies: (entry.missing_dependencies as string[]) ?? [],
  }));
  return { models };
}

function normaliseDatasets(payload: unknown): DatasetsResponse {
  return { datasets: asArray<DatasetStatus>(payload, "datasets") };
}

function normaliseRemoteStatus(payload: unknown): RemoteStatusResponse {
  return { datasets: asArray<RemoteDatasetStatus>(payload, "datasets") };
}

function normaliseHistory(payload: unknown): HistoryResponse {
  const items = asArray<HistoryItem>(payload, "items");
  const total =
    payload && typeof payload === "object"
      ? (payload as Record<string, unknown>).total
      : undefined;
  return { items, total: typeof total === "number" ? total : items.length };
}

function normaliseAnnotationQueue(payload: unknown): AnnotationQueueResponse {
  return { items: asArray<AnnotationItem>(payload, "items") };
}

function normaliseBenchmarks(payload: unknown): BenchmarksData {
  const benchmarks = asArray<BenchmarkResult>(payload, "benchmarks");
  const available =
    payload && typeof payload === "object" && "available" in (payload as object)
      ? Boolean((payload as Record<string, unknown>).available)
      : benchmarks.length > 0;
  return { available, benchmarks };
}

function normaliseAblation(payload: unknown): AblationData {
  const rows = asArray<AblationRow>(payload, "rows");
  const obj = (payload ?? {}) as Record<string, unknown>;
  return {
    available: "available" in obj ? Boolean(obj.available) : rows.length > 0,
    baseline: (obj.baseline as string) ?? null,
    rows,
  };
}

function normaliseCalibration(payload: unknown): CalibrationData {
  const obj = (payload ?? {}) as Record<string, unknown>;
  if (!payload || typeof payload !== "object") {
    return { available: false };
  }
  return {
    available: "available" in obj ? Boolean(obj.available) : true,
    reliability: (obj.reliability as CalibrationData["reliability"]) ?? null,
    risk_coverage: (obj.risk_coverage as CalibrationData["risk_coverage"]) ?? null,
    ece: (obj.ece as Record<string, number>) ?? null,
    brier: (obj.brier as Record<string, number>) ?? null,
    method: (obj.method as string) ?? null,
    notes: (obj.notes as string) ?? null,
  };
}

function normaliseResearchMetrics(payload: unknown): ResearchMetrics {
  if (!payload || typeof payload !== "object") return { available: false };
  const obj = payload as Record<string, unknown>;
  const available = "available" in obj ? Boolean(obj.available) : true;
  return {
    available,
    generated_at: (obj.generated_at as string) ?? null,
    model_comparison: (obj.model_comparison as ResearchMetrics["model_comparison"]) ?? null,
    confusion_matrices: (obj.confusion_matrices as ResearchMetrics["confusion_matrices"]) ?? null,
    per_class_f1: (obj.per_class_f1 as ResearchMetrics["per_class_f1"]) ?? null,
    multi_label_metrics: (obj.multi_label_metrics as ResearchMetrics["multi_label_metrics"]) ?? null,
    loss_curves: (obj.loss_curves as ResearchMetrics["loss_curves"]) ?? null,
    grounding_metrics: (obj.grounding_metrics as Record<string, number>) ?? null,
    dataset_distributions:
      (obj.dataset_distributions as ResearchMetrics["dataset_distributions"]) ?? null,
    error_analysis: (obj.error_analysis as ResearchMetrics["error_analysis"]) ?? null,
    latency: (obj.latency as ResearchMetrics["latency"]) ?? null,
    gpu_memory: (obj.gpu_memory as ResearchMetrics["gpu_memory"]) ?? null,
    experiment_configs:
      (obj.experiment_configs as ResearchMetrics["experiment_configs"]) ?? null,
  };
}

/* -------------------------------------------------------------------------- */
/* Analysis normalisers                                                        */
/*                                                                             */
/* The backend emits the canonical §24 report schema (evidence_type /          */
/* coordinates / source_model; a claim's single evidence_ids list). The UI     */
/* renders a richer, presentation-oriented shape (typed boxes/masks and        */
/* supporting vs. contradicting evidence). These mappers bridge the two so no  */
/* field is invented and nothing is silently dropped.                          */
/* -------------------------------------------------------------------------- */

function toNumberOrNull(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (typeof value === "string" && value.trim() !== "" && Number.isFinite(Number(value))) {
    return Number(value);
  }
  return null;
}

function toStringOrNull(value: unknown): string | null {
  if (typeof value === "string") return value;
  if (typeof value === "number" || typeof value === "boolean") return String(value);
  return null;
}

/** `[x1, y1, x2, y2]` pixel coordinates -> the UI's box shape. */
function coordinatesToBox(coordinates: unknown): BoundingBox | null {
  if (!Array.isArray(coordinates) || coordinates.length !== 4) return null;
  const nums = coordinates.map((v) => Number(v));
  if (nums.some((n) => !Number.isFinite(n))) return null;
  const [x1, y1, x2, y2] = nums;
  return {
    x: x1,
    y: y1,
    width: Math.max(0, x2 - x1),
    height: Math.max(0, y2 - y1),
    coordinate_space: "pixel",
  };
}

/** A data-URI segmentation artifact -> a raster mask overlay. */
function artifactToMask(
  artifact: unknown,
  evidenceId: string,
  label: string | null,
  score: number | null,
): MaskOverlay | null {
  if (typeof artifact !== "string" || !artifact.startsWith("data:image")) return null;
  const base64 = artifact.includes(",") ? artifact.slice(artifact.indexOf(",") + 1) : artifact;
  return { mask_id: `mask_${evidenceId}`, label, score, png_base64: base64, points: null, area_ratio: null };
}

function stanceToVerdict(stance: unknown): Verdict | null {
  if (stance === "SUPPORT") return "SUPPORTED";
  if (stance === "CONTRADICT") return "CONTRADICTED";
  return null;
}

function maxProbability(probabilities: Record<string, number>): number | null {
  const values = Object.values(probabilities).filter((v) => Number.isFinite(v));
  return values.length > 0 ? Math.max(...values) : null;
}

function normaliseEvidence(raw: unknown): EvidenceRecord {
  const record = (raw ?? {}) as Record<string, unknown>;
  const payload = (record.payload && typeof record.payload === "object"
    ? record.payload
    : {}) as Record<string, unknown>;
  const evidenceId = String(record.evidence_id ?? "");
  const label =
    toStringOrNull(payload.label) ??
    toStringOrNull(payload.target_object) ??
    toStringOrNull(payload.target) ??
    toStringOrNull(payload.grounding_label);
  const description =
    toStringOrNull(payload.caption) ??
    toStringOrNull(payload.region_description) ??
    toStringOrNull(payload.target);
  const score = toNumberOrNull(record.calibrated_confidence) ?? toNumberOrNull(record.raw_score);
  const timestamps = Array.isArray(record.timestamps) ? record.timestamps : [];
  const frameTimestamp = timestamps.length > 0 ? toNumberOrNull(timestamps[0]) : null;
  const type = (record.evidence_type as EvidenceType) ?? (record.type as EvidenceType) ?? "MODEL_PREDICTION";

  return {
    evidence_id: evidenceId,
    type,
    label,
    description,
    score,
    similarity: toNumberOrNull(payload.similarity),
    reliability: toStringOrNull(payload.reliability),
    bbox: coordinatesToBox(record.coordinates),
    mask: artifactToMask(record.artifact_reference, evidenceId, label, score),
    frame_timestamp: frameTimestamp,
    timestamp_verified: frameTimestamp != null ? record.timestamp_verified === true : null,
    source: toStringOrNull(record.source_model) ?? toStringOrNull(record.source),
    claim_id: toStringOrNull(record.claim_id),
    supports: stanceToVerdict(payload.stance),
    metadata: payload,
  };
}

function normaliseClaim(raw: unknown, evidenceById: Map<string, EvidenceRecord>): Claim {
  const record = (raw ?? {}) as Record<string, unknown>;
  const evidenceIds = Array.isArray(record.evidence_ids) ? record.evidence_ids.map(String) : [];
  const supporting: string[] = [];
  const contradicting: string[] = [];
  for (const id of evidenceIds) {
    const linked = evidenceById.get(id);
    if (linked?.supports === "CONTRADICTED") contradicting.push(id);
    else supporting.push(id);
  }
  const probabilities = (record.probabilities && typeof record.probabilities === "object"
    ? record.probabilities
    : {}) as Record<string, number>;
  const hallucinationType = toStringOrNull(record.hallucination_type);

  return {
    claim_id: String(record.claim_id ?? ""),
    text: String(record.text ?? ""),
    claim_type: toStringOrNull(record.claim_type),
    verdict: (record.verdict as Verdict) ?? null,
    confidence: maxProbability(probabilities),
    calibrated_confidence: maxProbability(probabilities),
    supporting_evidence_ids: supporting,
    contradicting_evidence_ids: contradicting,
    hallucination_categories: hallucinationType ? [hallucinationType] : [],
    explanation: toStringOrNull(record.corrected_claim),
    evidence_completeness: null,
  };
}

function normaliseSkipped(list: unknown): SkippedModel[] {
  if (!Array.isArray(list)) return [];
  return list.map((entry) => {
    const record = (entry ?? {}) as Record<string, unknown>;
    return {
      capability: String(record.capability ?? record.name ?? "unknown"),
      reason: String(record.reason ?? record.detail ?? ""),
    };
  });
}

function normaliseAnalysis(payload: unknown): AnalysisResponse {
  const record = (payload ?? {}) as Record<string, unknown>;
  const rawEvidence = Array.isArray(record.evidence) ? record.evidence : [];
  const evidence = rawEvidence.map(normaliseEvidence);
  const evidenceById = new Map(evidence.map((item) => [item.evidence_id, item]));
  const rawClaims = Array.isArray(record.claims) ? record.claims : [];

  return {
    analysis_id: String(record.analysis_id ?? ""),
    status: String(record.status ?? "completed"),
    media_type: toStringOrNull(record.media_type),
    question: toStringOrNull(record.question),
    original_response: toStringOrNull(record.original_response),
    overall_verdict: (record.overall_verdict as Verdict) ?? null,
    claims: rawClaims.map((claim) => normaliseClaim(claim, evidenceById)),
    evidence,
    hallucination_categories: Array.isArray(record.hallucination_categories)
      ? (record.hallucination_categories as string[])
      : [],
    summary: (record.summary as AnalysisSummary) ?? null,
    uncertainty: (record.uncertainty as UncertaintyInfo) ?? null,
    corrected_response: (record.corrected_response as CorrectedResponse | string) ?? null,
    reverification: (record.reverification as Reverification) ?? null,
    model_versions: (record.model_versions as Record<string, string>) ?? {},
    models_used: Array.isArray(record.models_used) ? (record.models_used as string[]) : [],
    models_skipped: normaliseSkipped(record.models_skipped),
    agent_trace: (record.agent_trace as AgentTraceStep[]) ?? [],
    processing_time_ms: toNumberOrNull(record.processing_time_ms),
    limitations: Array.isArray(record.limitations) ? (record.limitations as string[]) : [],
    error: toStringOrNull(record.error),
    created_at: toStringOrNull(record.created_at),
    media_url: toStringOrNull(record.media_url),
    media_reference: toStringOrNull(record.media_reference),
    boxes: (record.boxes as BoundingBox[]) ?? null,
    masks: (record.masks as MaskOverlay[]) ?? null,
  };
}

/** Normalise an analysis endpoint response that may be a result or a job. */
function normaliseAnalysisOrJob(payload: unknown): AnalysisResponse | JobStatus {
  const record = (payload ?? {}) as Record<string, unknown>;
  if (record.job_id && record.analysis_id === undefined) {
    const job = payload as JobStatus;
    if (job.result) job.result = normaliseAnalysis(job.result);
    return job;
  }
  return normaliseAnalysis(payload);
}

/* -------------------------------------------------------------------------- */
/* Public API surface                                                          */
/* -------------------------------------------------------------------------- */

export const api = {
  /* ---- Health ----------------------------------------------------------- */
  health: (signal?: AbortSignal) => request<HealthResponse>("/health", { signal }),
  gpu: (signal?: AbortSignal) => request<GpuHealth>("/health/gpu", { signal }),

  /* ---- Models ----------------------------------------------------------- */
  models: async (signal?: AbortSignal): Promise<ModelsResponse> =>
    normaliseModels(await request<unknown>("/models", { signal })),
  model: (modelId: string, signal?: AbortSignal) =>
    request<ModelManifest>(`/models/${encodeURIComponent(modelId)}`, { signal }),
  readiness: async (signal?: AbortSignal): Promise<ReadinessResponse> =>
    normaliseReadiness(await request<unknown>("/models/readiness", { signal })),

  /* ---- Uploads ---------------------------------------------------------- */
  uploadImage: (file: File, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file);
    return request<UploadResponse>("/upload/image", { method: "POST", form, signal });
  },
  uploadVideo: (file: File, signal?: AbortSignal) => {
    const form = new FormData();
    form.append("file", file);
    return request<UploadResponse>("/upload/video", { method: "POST", form, signal });
  },

  /* ---- Analysis --------------------------------------------------------- */
  analyzeImage: async (payload: ImageAnalysisRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/analysis/image", { method: "POST", body: payload, signal }),
    ),
  analyzeVideo: async (payload: VideoAnalysisRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/analysis/video", { method: "POST", body: payload, signal }),
    ),
  verifyClaim: async (payload: ClaimVerificationRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/verification/claim", { method: "POST", body: payload, signal }),
    ),
  grounding: async (payload: GroundingRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/grounding/analyze", { method: "POST", body: payload, signal }),
    ),
  segmentation: async (payload: SegmentationRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/segmentation/analyze", { method: "POST", body: payload, signal }),
    ),
  counterfactual: async (payload: CounterfactualRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/counterfactual/analyze", { method: "POST", body: payload, signal }),
    ),
  reactive: async (payload: GenerationRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/generation/reactive", { method: "POST", body: payload, signal }),
    ),
  proactive: async (payload: GenerationRequest, signal?: AbortSignal) =>
    normaliseAnalysisOrJob(
      await request<unknown>("/generation/proactive", { method: "POST", body: payload, signal }),
    ),

  /* ---- Jobs ------------------------------------------------------------- */
  job: async (jobId: string, signal?: AbortSignal): Promise<JobStatus> =>
    normaliseAnalysisOrJob(
      await request<unknown>(`/jobs/${encodeURIComponent(jobId)}`, { signal }),
    ) as JobStatus,
  cancelJob: (jobId: string) =>
    request<JobStatus>(`/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" }),
  /** EventSource URL for a job's SSE stream. */
  jobEventsUrl: (jobId: string) => buildUrl(`/jobs/${encodeURIComponent(jobId)}/events`),

  /* ---- Datasets --------------------------------------------------------- */
  datasets: async (signal?: AbortSignal): Promise<DatasetsResponse> =>
    normaliseDatasets(await request<unknown>("/datasets", { signal })),
  datasetAudit: async (signal?: AbortSignal): Promise<DatasetsResponse> =>
    normaliseDatasets(await request<unknown>("/datasets/audit", { signal })),
  remoteStatus: async (signal?: AbortSignal): Promise<RemoteStatusResponse> =>
    normaliseRemoteStatus(await request<unknown>("/datasets/remote-status", { signal })),

  /* ---- Research --------------------------------------------------------- */
  researchMetrics: async (signal?: AbortSignal): Promise<ResearchMetrics> =>
    normaliseResearchMetrics(await request<unknown>("/research/metrics", { signal })),
  benchmarks: async (signal?: AbortSignal): Promise<BenchmarksData> =>
    normaliseBenchmarks(await request<unknown>("/research/benchmarks", { signal })),
  ablation: async (signal?: AbortSignal): Promise<AblationData> =>
    normaliseAblation(await request<unknown>("/research/ablation", { signal })),
  calibration: async (signal?: AbortSignal): Promise<CalibrationData> =>
    normaliseCalibration(await request<unknown>("/research/calibration", { signal })),

  /* ---- Annotation ------------------------------------------------------- */
  annotationQueue: async (task?: AnnotationTask, signal?: AbortSignal): Promise<AnnotationQueueResponse> =>
    normaliseAnnotationQueue(
      await request<unknown>("/annotation/queue", { signal, query: task ? { task } : undefined }),
    ),
  submitReview: (payload: AnnotationReviewPayload) =>
    request<{ ok: boolean; item_id?: string }>("/annotation/review", {
      method: "POST",
      body: payload,
    }),
  submitTemporal: (payload: TemporalAnnotationPayload) =>
    request<{ ok: boolean; item_id?: string }>("/annotation/temporal", {
      method: "POST",
      body: payload,
    }),

  /* ---- History ---------------------------------------------------------- */
  history: async (signal?: AbortSignal): Promise<HistoryResponse> =>
    normaliseHistory(await request<unknown>("/history", { signal })),
  historyDetail: async (analysisId: string, signal?: AbortSignal): Promise<HistoryDetail> =>
    normaliseAnalysis(
      await request<unknown>(`/history/${encodeURIComponent(analysisId)}`, { signal }),
    ) as HistoryDetail,

  /* ---- Feedback / reports ---------------------------------------------- */
  feedback: (payload: FeedbackPayload) =>
    request<{ ok: boolean }>("/feedback", { method: "POST", body: payload }),
  report: (analysisId: string, signal?: AbortSignal) =>
    request<unknown>(`/reports/${encodeURIComponent(analysisId)}`, { signal }),

  /* ---- Settings --------------------------------------------------------- */
  getSettings: (signal?: AbortSignal) => request<AppSettings>("/settings", { signal }),
  updateSettings: (payload: AppSettings) =>
    request<AppSettings>("/settings", { method: "PUT", body: payload }),
};

export type ApiClient = typeof api;
