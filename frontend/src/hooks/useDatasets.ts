import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import type { DatasetStatus, RemoteDatasetStatus } from "@/types";

/** Dataset catalogue as reported by the backend. */
export function useDatasets() {
  return useQuery<DatasetStatus[]>({
    queryKey: queryKeys.datasets,
    queryFn: async ({ signal }) => (await api.datasets(signal)).datasets,
    staleTime: 60_000,
  });
}

/** Dataset audit artifacts (validated / incomplete / unavailable). */
export function useDatasetAudit() {
  return useQuery<DatasetStatus[]>({
    queryKey: queryKeys.datasetAudit,
    queryFn: async ({ signal }) => (await api.datasetAudit(signal)).datasets,
    staleTime: 60_000,
  });
}

/** Remote (streaming) source reachability. */
export function useRemoteStatus() {
  return useQuery<RemoteDatasetStatus[]>({
    queryKey: queryKeys.remoteStatus,
    queryFn: async ({ signal }) => (await api.remoteStatus(signal)).datasets,
    staleTime: 30_000,
  });
}
