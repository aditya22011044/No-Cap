/**
 * NO-CAP AI — shared frontend types.
 *
 * These interfaces mirror the FastAPI/Pydantic schemas and the Python contracts
 * (src/data/schema.py, src/ml/registry_manifest.py, src/verification/taxonomy.py).
 * Optional/nullable fields are explicit: a `null` value means the backend has not
 * produced that artifact yet — the UI must never invent it.
 */

/* -------------------------------------------------------------------------- */
/* Taxonomy (mirrors src/verification/taxonomy.py)                            */
/* -------------------------------------------------------------------------- */

export const VERDICTS = ["SUPPORTED", "CONTRADICTED", "INSUFFICIENT_EVIDENCE"] as const;
export type Verdict = (typeof VERDICTS)[number];

export const CLAIM_CATEGORIES = [
  "OBJECT",
  "ATTRIBUTE",
  "COUNT",
  "SPATIAL",
  "RELATIONSHIP",
  "ACTION",
  "TEMPORAL",
  "TEXT",
  "GENERAL_SEMANTIC",
] as const;

export const HALLUCINATION_CATEGORIES = [
  "OBJECT",
  "ATTRIBUTE",
  "COUNT",
  "SPATIAL",
  "RELATIONSHIP",
  "ACTION",
  "TEMPORAL",
  "GENERAL_SEMANTIC",
  "GROUNDING_HALLUCINATION",
  "SEGMENTATION_HALLUCINATION",
  "FALSE_POSITIVE_GROUNDING",
  "OBJECT_SUBSTITUTION_ERROR",
  "DISTRACTOR_CONFUSION",
  "FALSE_PREMISE",
  "COMPOSITIONAL_REASONING_ERROR",
] as const;

export const GROUNDING_LABELS = [
  "VALID_GROUNDING",
  "INCORRECT_GROUNDING",
  "DISTRACTOR_CONFUSION",
  "INSUFFICIENT_EVIDENCE",
] as const;

export const ANSWERABILITY_LABELS = ["ANSWERABLE", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS"] as const;

export const EVIDENCE_TYPES = [
  "DETECTION",
  "SEGMENTATION",
  "IMAGE_TEXT_SIM",
  "SCENE_GRAPH_TRIPLET",
  "REGION_DESCRIPTION",
  "VIDEO_FRAME",
  "QUESTION_PREMISE",
  "RETRIEVED_DOCUMENT",
  "CAPTION",
  "ANNOTATION",
  "MODEL_PREDICTION",
  "CALIBRATION",
] as const;
export type EvidenceType = (typeof EVIDENCE_TYPES)[number] | string;

export const MODEL_STATES = [
  "NOT_PREPARED",
  "NOT_TRAINED",
  "CHECKPOINT_AVAILABLE",
  "TRAINING",
  "TRAINED",
  "READY",
  "LOADED",
  "INCOMPATIBLE",
  "ERROR",
] as const;
export type ModelState = (typeof MODEL_STATES)[number];

export type DatasetAuditState = "unavailable" | "incomplete" | "validated";
export type JobState = "queued" | "running" | "completed" | "failed" | "cancelled";
export type ThemeMode = "dark" | "light";

/* -------------------------------------------------------------------------- */
/* Geometry / media primitives                                                */
/* -------------------------------------------------------------------------- */

export interface BoundingBox {
  /** Normalised or pixel coordinates — the backend reports which via `coordinate_space`. */
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string | null;
  score?: number | null;
  coordinate_space?: "pixel" | "normalized" | null;
}

export interface MaskOverlay {
  mask_id: string;
  label?: string | null;
  score?: number | null;
  /** Polygon outline points in pixel space, when the backend sends vector masks. */
  points?: Array<[number, number]> | null;
  /** Base64-encoded RGBA or grayscale PNG mask when the backend sends raster masks. */
  png_base64?: string | null;
  area_ratio?: number | null;
}

export interface TemporalSegment {
  start: number;
  end: number;
  description?: string | null;
  entities?: string[] | null;
  order?: number | null;
  verified?: boolean | null;
}

/* -------------------------------------------------------------------------- */
/* Evidence graph                                                             */
/* -------------------------------------------------------------------------- */

export interface EvidenceRecord {
  evidence_id: string;
  type: EvidenceType;
  label?: string | null;
  description?: string | null;
  score?: number | null;
  similarity?: number | null;
  reliability?: string | null;
  bbox?: BoundingBox | null;
  mask?: MaskOverlay | null;
  frame_timestamp?: number | null;
  /** true = timestamps validated against sampled frames; false = estimated only. */
  timestamp_verified?: boolean | null;
  source?: string | null;
  claim_id?: string | null;
  supports?: Verdict | null;
  metadata?: Record<string, unknown> | null;
}

/* -------------------------------------------------------------------------- */
/* Claims and analysis response                                               */
/* -------------------------------------------------------------------------- */

export interface Claim {
  claim_id: string;
  text: string;
  claim_type?: string | null;
  verdict: Verdict | null;
  confidence?: number | null;
  calibrated_confidence?: number | null;
  supporting_evidence_ids?: string[];
  contradicting_evidence_ids?: string[];
  hallucination_categories?: string[];
  explanation?: string | null;
  evidence_completeness?: number | null;
}

export interface UncertaintyInfo {
  answerability?: string | null;
  image_quality?: Record<string, number> | null;
  evidence_coverage?: number | null;
  model_disagreement?: number | null;
  calibrated_confidence?: number | null;
  raw_confidence?: number | null;
  abstention?: boolean | null;
  abstain?: boolean | null;
  recommended_clarification?: string | null;
  explanation?: string | null;
}

export interface DiffSegment {
  op: "equal" | "insert" | "delete";
  text: string;
}

export interface CorrectedResponse {
  text: string;
  changed?: boolean | null;
  diff?: DiffSegment[] | null;
  rationale?: string | null;
}

export interface Reverification {
  verdict: Verdict | null;
  confidence?: number | null;
  improved?: boolean | null;
  notes?: string | null;
}

export interface AgentTraceStep {
  step: number | string;
  tool?: string | null;
  action?: string | null;
  status?: string | null;
  detail?: string | null;
  duration_ms?: number | null;
  timestamp?: string | null;
}

export interface AnalysisSummary {
  total_claims: number;
  supported_claims: number;
  contradicted_claims: number;
  insufficient_evidence_claims: number;
  hallucination_rate?: number;
}

export interface SkippedModel {
  capability: string;
  reason: string;
}

export interface AnalysisResponse {
  analysis_id: string;
  status: string;
  media_type?: string | null;
  question?: string | null;
  original_response?: string | null;
  overall_verdict?: Verdict | null;
  claims: Claim[];
  evidence: EvidenceRecord[];
  hallucination_categories: string[];
  summary?: AnalysisSummary | null;
  uncertainty?: UncertaintyInfo | null;
  corrected_response?: CorrectedResponse | string | null;
  reverification?: Reverification | null;
  model_versions?: Record<string, string>;
  models_used?: string[];
  models_skipped?: SkippedModel[];
  agent_trace?: AgentTraceStep[];
  processing_time_ms?: number | null;
  limitations?: string[];
  error?: string | null;
  created_at?: string | null;
  media_url?: string | null;
  media_reference?: string | null;
  /** Grounding/segmentation specific payloads (optional extras). */
  boxes?: BoundingBox[] | null;
  masks?: MaskOverlay[] | null;
}

/* -------------------------------------------------------------------------- */
/* Jobs / SSE                                                                 */
/* -------------------------------------------------------------------------- */

export interface JobStatus {
  job_id: string;
  status: JobState;
  progress?: number | null;
  stage?: string | null;
  message?: string | null;
  result?: AnalysisResponse | null;
  error?: string | null;
  created_at?: string | null;
  updated_at?: string | null;
}

export interface JobEvent {
  job_id: string;
  event: string; // "started" | "progress" | "stage" | "log" | "completed" | "error"
  progress?: number | null;
  stage?: string | null;
  message?: string | null;
  data?: Record<string, unknown> | null;
  timestamp?: string | null;
}

/* -------------------------------------------------------------------------- */
/* Models registry (mirrors ModelManifest)                                    */
/* -------------------------------------------------------------------------- */

export interface ModelManifest {
  model_id: string;
  model_version: string;
  architecture?: string | null;
  artifact_location?: string | null;
  state: ModelState;
  training_config?: Record<string, unknown> | null;
  dataset_version?: string | null;
  dataset_fingerprint?: string | null;
  feature_schema?: Record<string, unknown> | null;
  feature_schema_hash?: string | null;
  split_manifest_hash?: string | null;
  validation_metrics?: Record<string, number> | null;
  calibration_status?: string | null;
  foundation_model_dependencies?: string[] | null;
  file_checksum?: string | null;
  training_timestamp?: string | null;
  last_completed_epoch?: number | null;
  global_training_step?: number | null;
  compatibility?: Record<string, unknown> | null;
  error?: string | null;

  /* Optional presentation fields the backend may enrich manifests with. */
  purpose?: string | null;
  training_status?: string | null;
  readiness?: string | null;
  loaded_device?: string | null;
  artifact_size_bytes?: number | null;
  slurm_command?: string | null;
}

export interface ModelReadiness {
  model_id: string;
  ready: boolean;
  state: ModelState;
  detail?: string | null;
  missing_dependencies?: string[];
}

/* -------------------------------------------------------------------------- */
/* Datasets                                                                   */
/* -------------------------------------------------------------------------- */

export interface DatasetStatus {
  name: string;
  access?: string | null; // remote | local | mount | cache
  source?: string | null; // kaggle | huggingface | local
  role?: string | null; // train | external_benchmark | evaluation
  version?: string | null;
  available?: boolean | null;
  audit_status?: DatasetAuditState | null;
  media_count?: number | null;
  annotation_count?: number | null;
  validated_sample_count?: number | null;
  missing_files?: number | null;
  corrupted_files?: number | null;
  duplicate_media?: number | null;
  streaming_compatible?: boolean | null;
  network_status?: string | null;
  cache_usage_gb?: number | null;
  tasks?: string[] | null;
  usage?: string[] | null;
  notes?: string | null;
  error?: string | null;
}

export interface RemoteDatasetStatus {
  dataset: string;
  reachable?: boolean | null;
  latency_ms?: number | null;
  message?: string | null;
  checked_at?: string | null;
}

/* -------------------------------------------------------------------------- */
/* Research artifacts                                                          */
/* -------------------------------------------------------------------------- */

export interface ModelComparisonRow {
  model: string;
  [metric: string]: string | number | null;
}

export interface ConfusionMatrixData {
  labels: string[];
  matrix: number[][];
}

export interface PerClassMetric {
  label: string;
  precision?: number | null;
  recall?: number | null;
  f1?: number | null;
  support?: number | null;
}

export interface MultiLabelMetrics {
  labels: string[];
  per_label_f1: number[];
  macro_f1?: number | null;
  micro_f1?: number | null;
  samples?: number | null;
}

export interface LossCurvePoint {
  epoch: number;
  train_loss?: number | null;
  val_loss?: number | null;
}

export interface DistributionPoint {
  category: string;
  count: number;
}

export interface ErrorAnalysisItem {
  analysis_id?: string | null;
  category: string;
  detail: string;
  count?: number | null;
}

export interface LatencyPoint {
  model: string;
  p50_ms?: number | null;
  p90_ms?: number | null;
  p99_ms?: number | null;
  mean_ms?: number | null;
}

export interface GpuMemoryPoint {
  model: string;
  peak_mb?: number | null;
  reserved_mb?: number | null;
}

export interface ResearchMetrics {
  available: boolean;
  generated_at?: string | null;
  model_comparison?: ModelComparisonRow[] | null;
  confusion_matrices?: Record<string, ConfusionMatrixData> | null;
  per_class_f1?: Record<string, PerClassMetric[]> | null;
  multi_label_metrics?: Record<string, MultiLabelMetrics> | null;
  loss_curves?: Record<string, LossCurvePoint[]> | null;
  grounding_metrics?: Record<string, number> | null;
  dataset_distributions?: Record<string, DistributionPoint[]> | null;
  error_analysis?: ErrorAnalysisItem[] | null;
  latency?: LatencyPoint[] | null;
  gpu_memory?: GpuMemoryPoint[] | null;
  experiment_configs?: Array<Record<string, unknown>> | null;
}

export interface CalibrationPoint {
  bin: number;
  confidence: number;
  accuracy: number;
  count?: number | null;
}

export interface RiskCoveragePoint {
  coverage: number;
  risk: number;
}

export interface CalibrationData {
  available: boolean;
  reliability?: Record<string, CalibrationPoint[]> | null;
  risk_coverage?: Record<string, RiskCoveragePoint[]> | null;
  ece?: Record<string, number> | null;
  brier?: Record<string, number> | null;
  method?: string | null;
  notes?: string | null;
}

export interface AblationRow {
  name: string;
  metrics: Record<string, number>;
  notes?: string | null;
}

export interface AblationData {
  available: boolean;
  baseline?: string | null;
  rows: AblationRow[];
}

export interface BenchmarkResult {
  dataset: string;
  protocol?: string | null; // "official" | "custom"
  metric?: string | null;
  baseline?: number | null;
  nocap?: number | null;
  available: boolean;
  splits?: Record<string, number> | null;
  notes?: string | null;
}

export interface BenchmarksData {
  available: boolean;
  benchmarks: BenchmarkResult[];
}

/* -------------------------------------------------------------------------- */
/* Annotation                                                                  */
/* -------------------------------------------------------------------------- */

export type AnnotationTask =
  | "claim_verification"
  | "label_correction"
  | "grounding_validation"
  | "segmentation_validation"
  | "temporal_annotation"
  | "counterfactual_review"
  | "ambiguous";

export interface CounterfactualPair {
  original_url?: string | null;
  counterfactual_url?: string | null;
  original_category?: string | null;
  replacement_category?: string | null;
  target_query?: string | null;
}

export interface AnnotationItem {
  item_id: string;
  task_type: AnnotationTask;
  media_type?: string | null;
  media_url?: string | null;
  video_url?: string | null;
  question?: string | null;
  claim_text?: string | null;
  model_verdict?: Verdict | null;
  model_confidence?: number | null;
  candidate_verdict?: Verdict | null;
  boxes?: BoundingBox[] | null;
  masks?: MaskOverlay[] | null;
  reference_labels?: string[] | null;
  segments?: TemporalSegment[] | null;
  pair?: CounterfactualPair | null;
  status?: string | null;
  priority?: number | null;
  notes?: string | null;
}

export interface AnnotationReviewPayload {
  item_id: string;
  task_type: AnnotationTask;
  verdict?: Verdict | null;
  corrected_label?: string | null;
  accepted?: boolean | null;
  notes?: string | null;
  reviewed_by?: string | null;
}

export interface TemporalAnnotationPayload {
  item_id: string;
  segments: TemporalSegment[];
  verified: boolean;
  notes?: string | null;
  reviewed_by?: string | null;
}

/* -------------------------------------------------------------------------- */
/* History, settings, health, uploads                                         */
/* -------------------------------------------------------------------------- */

export interface HistoryItem {
  analysis_id: string;
  media_type?: string | null;
  status: string;
  overall_verdict?: Verdict | null;
  created_at?: string | null;
  processing_time_ms?: number | null;
  question?: string | null;
  summary?: string | null;
}

export interface HistoryDetail extends AnalysisResponse {
  media_url?: string | null;
}

export interface AppSettings {
  backend_base_url?: string | null;
  theme?: ThemeMode | null;
  verdict_threshold?: number | null;
  abstain_below_confidence?: number | null;
  hallucination_thresholds?: Record<string, number> | null;
  annotation_preferences?: {
    auto_advance?: boolean;
    require_notes?: boolean;
    default_task?: AnnotationTask | null;
  } | null;
}

export interface HealthResponse {
  status: string;
  version?: string | null;
  uptime_seconds?: number | null;
  models_loaded?: number | null;
  database?: string | null;
  message?: string | null;
}

export interface GpuDevice {
  index: number;
  name: string;
  memory_total_mb?: number | null;
  memory_used_mb?: number | null;
  utilization?: number | null;
}

export interface GpuHealth {
  available: boolean;
  device_count?: number | null;
  devices?: GpuDevice[];
  cuda_version?: string | null;
  message?: string | null;
}

export interface UploadResponse {
  file_id: string;
  filename?: string;
  url?: string;
  media_type?: string;
  size_bytes?: number;
}

export interface VerificationSettings {
  verdict_threshold?: number;
  abstain_below_confidence?: number;
  require_evidence_for_support?: boolean;
  use_calibrated_probabilities?: boolean;
  enable_proactive_mode?: boolean;
}

export interface ImageAnalysisRequest {
  file_id?: string;
  media_url?: string;
  question?: string;
  candidate_answer?: string;
  claim?: string;
  settings?: VerificationSettings;
}

export interface VideoAnalysisRequest extends ImageAnalysisRequest {
  frames?: number;
  adaptive_sampling?: boolean;
  caption?: string;
}

export interface ClaimVerificationRequest {
  claim: string;
  media_url?: string;
  file_id?: string;
  context?: string;
  settings?: VerificationSettings;
}

export interface GroundingRequest {
  query: string;
  file_id?: string;
  media_url?: string;
  box_threshold?: number;
  text_threshold?: number;
}

export interface SegmentationRequest {
  query?: string;
  file_id?: string;
  media_url?: string;
  max_masks?: number;
  min_mask_area_ratio?: number;
}

export interface CounterfactualRequest {
  query: string;
  original_file_id?: string;
  counterfactual_file_id?: string;
  original_url?: string;
  counterfactual_url?: string;
  original_category?: string;
  replacement_category?: string;
}

export interface GenerationRequest {
  file_id?: string;
  media_url?: string;
  question?: string;
  settings?: VerificationSettings;
}

export interface FeedbackPayload {
  analysis_id: string;
  claim_id?: string;
  rating?: "correct" | "incorrect" | "uncertain";
  comment?: string;
}

/* -------------------------------------------------------------------------- */
/* API envelopes (tolerant of both wrapped and bare payloads)                 */
/* -------------------------------------------------------------------------- */

export interface ModelsResponse {
  models: ModelManifest[];
}

export interface ReadinessResponse {
  models: ModelReadiness[];
}

export interface DatasetsResponse {
  datasets: DatasetStatus[];
}

export interface RemoteStatusResponse {
  datasets: RemoteDatasetStatus[];
}

export interface HistoryResponse {
  items: HistoryItem[];
  total?: number;
}

export interface AnnotationQueueResponse {
  items: AnnotationItem[];
}

export interface ApiErrorEnvelope {
  detail?: string | { msg?: string }[];
  message?: string;
  error?: string;
}
