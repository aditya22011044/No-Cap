import { QueryClient } from "@tanstack/react-query";

/**
 * Shared TanStack Query client.
 *
 * We deliberately keep retries modest: the backend returns structured
 * model-not-ready errors that should surface quickly rather than be retried.
 */
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      retry: 1,
      refetchOnWindowFocus: false,
      staleTime: 30_000,
    },
    mutations: {
      retry: 0,
    },
  },
});

export const queryKeys = {
  health: ["health"] as const,
  gpu: ["health", "gpu"] as const,
  models: ["models"] as const,
  model: (id: string) => ["models", id] as const,
  readiness: ["models", "readiness"] as const,
  datasets: ["datasets"] as const,
  datasetAudit: ["datasets", "audit"] as const,
  remoteStatus: ["datasets", "remote-status"] as const,
  researchMetrics: ["research", "metrics"] as const,
  benchmarks: ["research", "benchmarks"] as const,
  ablation: ["research", "ablation"] as const,
  calibration: ["research", "calibration"] as const,
  annotationQueue: ["annotation", "queue"] as const,
  history: ["history"] as const,
  historyDetail: (id: string) => ["history", id] as const,
  settings: ["settings"] as const,
  job: (id: string) => ["jobs", id] as const,
};
