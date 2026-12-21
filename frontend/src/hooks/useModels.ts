import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import type { ModelManifest, ModelReadiness } from "@/types";

/** Full model registry (per-model manifests). */
export function useModels() {
  return useQuery<ModelManifest[]>({
    queryKey: queryKeys.models,
    queryFn: async ({ signal }) => (await api.models(signal)).models,
    staleTime: 60_000,
  });
}

/** Readiness summary for every model. */
export function useModelReadiness() {
  return useQuery<ModelReadiness[]>({
    queryKey: queryKeys.readiness,
    queryFn: async ({ signal }) => (await api.readiness(signal)).models,
    staleTime: 60_000,
  });
}

/** A single model manifest by id. */
export function useModel(modelId: string | undefined) {
  return useQuery<ModelManifest>({
    queryKey: modelId ? queryKeys.model(modelId) : ["models", "missing"],
    queryFn: ({ signal }) => api.model(modelId as string, signal),
    enabled: Boolean(modelId),
  });
}
