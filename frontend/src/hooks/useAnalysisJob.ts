import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, api } from "@/lib/api";
import { useAnalysisStore } from "@/store/analysisStore";
import type { AnalysisResponse, JobEvent, JobStatus, JobState } from "@/types";

export interface JobStream {
  status: JobState | "idle";
  progress: number;
  stage: string | null;
  message: string | null;
  events: JobEvent[];
  result: AnalysisResponse | null;
  error: string | null;
}

const EMPTY_STREAM: JobStream = {
  status: "idle",
  progress: 0,
  stage: null,
  message: null,
  events: [],
  result: null,
  error: null,
};

function isAnalysisResponse(value: unknown): value is AnalysisResponse {
  return Boolean(value && typeof value === "object" && "analysis_id" in (value as object));
}

function isJobStatus(value: unknown): value is JobStatus {
  return Boolean(value && typeof value === "object" && "job_id" in (value as object) && "status" in (value as object));
}

/**
 * Manages a single analysis job: it opens an EventSource against
 * `/api/jobs/{id}/events`, folds incoming events into a stream state and writes
 * the final {@link AnalysisResponse} back into the analysis store.
 *
 * The hook also accepts synchronous responses (endpoints may return a completed
 * analysis directly instead of a job id).
 */
export function useAnalysisJob() {
  const [stream, setStream] = useState<JobStream>(EMPTY_STREAM);
  const sourceRef = useRef<EventSource | null>(null);
  const jobIdRef = useRef<string | null>(null);

  const setStoreResult = useAnalysisStore((s) => s.setResult);
  const setStoreJobId = useAnalysisStore((s) => s.setJobId);
  const setStoreError = useAnalysisStore((s) => s.setError);

  const closeStream = useCallback(() => {
    if (sourceRef.current) {
      sourceRef.current.close();
      sourceRef.current = null;
    }
  }, []);

  const reset = useCallback(() => {
    closeStream();
    jobIdRef.current = null;
    setStream(EMPTY_STREAM);
  }, [closeStream]);

  const handleFinal = useCallback(
    (result: AnalysisResponse) => {
      setStoreResult(result);
      setStream((prev) => ({ ...prev, status: "completed", progress: 100, result }));
      setStoreJobId(null);
      JOB_STATUS_CACHE.delete(jobIdRef.current ?? "");
    },
    [setStoreJobId, setStoreResult],
  );

  const appendEvent = useCallback(
    (event: JobEvent) => {
      setStream((prev) => ({
        ...prev,
        events: [...prev.events, event],
        progress: typeof event.progress === "number" ? event.progress : prev.progress,
        stage: event.stage ?? prev.stage,
        message: event.message ?? prev.message,
      }));
    },
    [],
  );

  const openStream = useCallback(
    (jobId: string) => {
      closeStream();
      jobIdRef.current = jobId;
      setStoreJobId(jobId);

      const source = new EventSource(api.jobEventsUrl(jobId));
      sourceRef.current = source;

      const onTerminal = (payload: unknown) => {
        const obj = (payload ?? {}) as Record<string, unknown>;
        const result = obj.result;
        if (isAnalysisResponse(result)) {
          handleFinal(result);
        } else if (isAnalysisResponse(payload)) {
          handleFinal(payload);
        } else {
          // No inline result — fetch the authoritative job record.
          void api
            .job(jobId)
            .then((status) => {
              if (status.result) handleFinal(status.result);
              else
                setStream((prev) => ({
                  ...prev,
                  status: (obj.status as JobState) ?? "completed",
                }));
            })
            .catch(() => setStream((prev) => ({ ...prev, status: "completed" })));
        }
        closeStream();
      };

      const handle = (raw: MessageEvent) => {
        let parsed: JobEvent;
        try {
          const data = JSON.parse(raw.data) as Record<string, unknown>;
          parsed = {
            job_id: jobId,
            event: String(data.event ?? raw.type ?? "message"),
            progress: typeof data.progress === "number" ? data.progress : null,
            stage: (data.stage as string) ?? null,
            message: (data.message as string) ?? null,
            data,
            timestamp: (data.timestamp as string) ?? null,
          };
        } catch {
          parsed = { job_id: jobId, event: raw.type || "message", message: raw.data };
        }

        appendEvent(parsed);

        if (parsed.stage || parsed.event === "stage") {
          setStream((prev) => ({ ...prev, status: "running" }));
        }

        if (parsed.event === "completed" || parsed.event === "done" || parsed.event === "result") {
          onTerminal(parsed.data ?? parsed);
        } else if (parsed.event === "error" || parsed.event === "failed") {
          setStream((prev) => ({
            ...prev,
            status: "failed",
            error: parsed.message ?? "Analysis failed",
          }));
          setStoreError(parsed.message ?? "Analysis failed");
          closeStream();
        }
      };

      source.addEventListener("message", handle);
      source.addEventListener("progress", handle);
      source.addEventListener("stage", handle);
      source.addEventListener("log", handle);
      source.addEventListener("completed", handle);
      source.addEventListener("result", handle);
      source.addEventListener("error", (raw) => {
        // Distinguish a genuine stream error from a named "error" event payload.
        const event = raw as MessageEvent;
        if (event.data) {
          handle(event);
          return;
        }
        closeStream();
        void api
          .job(jobId)
          .then((status) => {
            if (status.result) handleFinal(status.result);
            else
              setStream((prev) => ({
                ...prev,
                status: status.status,
                error: status.error ?? prev.error,
              }));
          })
          .catch(() =>
            setStream((prev) => ({
              ...prev,
              status: "failed",
              error: "Lost connection to the analysis event stream.",
            })),
          );
      });
    },
    [appendEvent, closeStream, handleFinal, setStoreError, setStoreJobId],
  );

  const begin = useCallback(
    async (runner: (signal: AbortSignal) => Promise<AnalysisResponse | JobStatus>) => {
      reset();
      setStoreError(null);
      setStream({ ...EMPTY_STREAM, status: "running", message: "Submitting analysis…" });
      try {
        const response = await runner(new AbortController().signal);
        if (isJobStatus(response)) {
          if (response.result) {
            handleFinal(response.result);
          } else {
            setStream((prev) => ({
              ...prev,
              status: response.status ?? "running",
              progress: response.progress ?? prev.progress,
              stage: response.stage ?? prev.stage,
              message: response.message ?? prev.message,
            }));
            openStream(response.job_id);
          }
        } else if (isAnalysisResponse(response)) {
          handleFinal(response);
        }
      } catch (error) {
        const message =
          error instanceof ApiError
            ? error.message
            : error instanceof Error
              ? error.message
              : "Analysis failed";
        setStream((prev) => ({ ...prev, status: "failed", error: message }));
        setStoreError(message);
      }
    },
    [handleFinal, openStream, reset, setStoreError],
  );

  const cancel = useCallback(async () => {
    const jobId = jobIdRef.current;
    if (!jobId) return;
    try {
      await api.cancelJob(jobId);
    } catch {
      /* cancellation is best-effort */
    }
    closeStream();
    setStream((prev) => ({ ...prev, status: "cancelled", message: "Cancelled by user." }));
    setStoreJobId(null);
  }, [closeStream, setStoreJobId]);

  useEffect(() => closeStream, [closeStream]);

  return {
    stream,
    isRunning: stream.status === "running" || stream.status === "queued",
    begin,
    cancel,
    reset,
  };
}

/** Small in-memory cache for job status polling (avoids duplicate fetches). */
const JOB_STATUS_CACHE = new Map<string, JobStatus>();
export { JOB_STATUS_CACHE };
