import { useQuery } from "@tanstack/react-query";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import type {
  AblationData,
  BenchmarksData,
  CalibrationData,
  ResearchMetrics,
} from "@/types";

/** Aggregate research metrics (comparisons, F1, loss curves, latency…). */
export function useResearchMetrics() {
  return useQuery<ResearchMetrics>({
    queryKey: queryKeys.researchMetrics,
    queryFn: ({ signal }) => api.researchMetrics(signal),
    staleTime: 120_000,
  });
}

/** Benchmark results (HallusionBench / HalluSegBench and others). */
export function useBenchmarks() {
  return useQuery<BenchmarksData>({
    queryKey: queryKeys.benchmarks,
    queryFn: ({ signal }) => api.benchmarks(signal),
    staleTime: 120_000,
  });
}

/** Ablation study rows. */
export function useAblation() {
  return useQuery<AblationData>({
    queryKey: queryKeys.ablation,
    queryFn: ({ signal }) => api.ablation(signal),
    staleTime: 120_000,
  });
}

/** Calibration artifacts (reliability + risk–coverage). */
export function useCalibration() {
  return useQuery<CalibrationData>({
    queryKey: queryKeys.calibration,
    queryFn: ({ signal }) => api.calibration(signal),
    staleTime: 120_000,
  });
}
