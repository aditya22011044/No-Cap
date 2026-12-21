import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import type { GpuHealth, HealthResponse } from "@/types";

/** Backend liveness + version info. */
export function useHealth() {
  return useQuery<HealthResponse>({
    queryKey: queryKeys.health,
    queryFn: ({ signal }) => api.health(signal),
    refetchInterval: 30_000,
  });
}

/** GPU availability as reported by the backend (nvidia-smi / torch). */
export function useGpuHealth() {
  return useQuery<GpuHealth>({
    queryKey: queryKeys.gpu,
    queryFn: ({ signal }) => api.gpu(signal),
    refetchInterval: 60_000,
  });
}
