import { api } from "@/lib/api";
import type { AnalysisResponse, JobStatus } from "@/types";

function isAnalysisResponse(value: AnalysisResponse | JobStatus): value is AnalysisResponse {
  return "analysis_id" in value;
}

export interface ResolveOptions {
  intervalMs?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
}

/**
 * Resolves an analysis that may be returned synchronously OR as a background
 * job. When a job id is returned we poll `/jobs/{id}` until a result, failure
 * or timeout — the backend never fabricates a result, so neither do we.
 */
export async function resolveAnalysis(
  result: AnalysisResponse | JobStatus,
  options: ResolveOptions = {},
): Promise<AnalysisResponse> {
  if (isAnalysisResponse(result)) return result;
  if (result.result) return result.result;

  const intervalMs = options.intervalMs ?? 1000;
  const timeoutMs = options.timeoutMs ?? 180_000;
  const startedAt = Date.now();
  const jobId = result.job_id;

  while (Date.now() - startedAt < timeoutMs) {
    if (options.signal?.aborted) throw new Error("Analysis cancelled.");
    // eslint-disable-next-line no-await-in-loop
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
    // eslint-disable-next-line no-await-in-loop
    const status = await api.job(jobId, options.signal);
    if (status.result) return status.result;
    if (status.status === "failed") throw new Error(status.error ?? "Analysis failed.");
    if (status.status === "cancelled") throw new Error("Analysis cancelled.");
    if (status.status === "completed" && !status.result) {
      throw new Error("The analysis job completed without a result payload.");
    }
  }

  throw new Error("Timed out waiting for the analysis to complete.");
}

/** Submit an analysis request and resolve it to a final AnalysisResponse. */
export async function runAnalysis(
  submit: () => Promise<AnalysisResponse | JobStatus>,
  options: ResolveOptions = {},
): Promise<AnalysisResponse> {
  return resolveAnalysis(await submit(), options);
}
