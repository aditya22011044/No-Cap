import type { ReactNode } from "react";
import { Boxes, GitCompareArrows } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { StatusBadge } from "@/components/ui/status-badge";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { useBenchmarks, useResearchMetrics } from "@/hooks/useResearch";
import { useDatasets } from "@/hooks/useDatasets";
import { humanizeEnum } from "@/lib/utils";
import type { BenchmarkResult } from "@/types";

function isHalluSeg(value: string): boolean {
  const lower = value.toLowerCase();
  return lower.includes("halluseg") || lower.includes("hallu_data") || lower.includes("segbench");
}

export default function HalluSegBench() {
  const benchmarks = useBenchmarks();
  const datasets = useDatasets();
  const metrics = useResearchMetrics();

  const benchmark: BenchmarkResult | undefined = (benchmarks.data?.benchmarks ?? []).find((b) =>
    isHalluSeg(b.dataset),
  );
  const dataset = (datasets.data ?? []).find((d) => isHalluSeg(d.name));
  const grounding = metrics.data?.grounding_metrics ?? null;

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Research"
        title="HalluSegBench"
        description="Counterfactual segmentation hallucination benchmark. Official scores are never reported when only a custom subset has been evaluated."
      />

      <QueryState
        isLoading={benchmarks.isLoading || datasets.isLoading}
        isError={benchmarks.isError && datasets.isError}
        error={benchmarks.error ?? datasets.error}
        onRetry={() => {
          void benchmarks.refetch();
          void datasets.refetch();
        }}
        skeletonRows={4}
        isEmpty={false}
      >
        <div className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-3">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2">
                  <Boxes className="h-3.5 w-3.5 text-accent" /> Benchmark Status
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-3">
                <StatusBadge
                  kind="generic"
                  value={benchmark ? (benchmark.available ? "Evaluated" : "Not Evaluated") : null}
                />
                {benchmark ? (
                  <>
                    <Row label="Protocol">
                      <Badge variant={benchmark.protocol === "custom" ? "insufficient" : "outline"} className="text-[10px]">
                        {benchmark.protocol === "custom" ? "Custom subset (not official)" : "Official"}
                      </Badge>
                    </Row>
                    <Row label="Metric" value={benchmark.metric ?? "—"} />
                    <Row
                      label="Baseline"
                      value={benchmark.baseline === null || benchmark.baseline === undefined ? "—" : benchmark.baseline.toFixed(4)}
                    />
                    <Row
                      label="NO-CAP AI"
                      value={benchmark.nocap === null || benchmark.nocap === undefined ? "—" : benchmark.nocap.toFixed(4)}
                    />
                  </>
                ) : (
                  <p className="text-xs text-muted-foreground">
                    No HalluSegBench result artifact was found.
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2">
                  <GitCompareArrows className="h-3.5 w-3.5 text-accent" /> Counterfactual Pairs
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {!dataset ? (
                  <p className="text-xs text-muted-foreground">Dataset not present in the inventory.</p>
                ) : (
                  <>
                    <Row label="Valid counterfactual pairs" value={dataset.validated_sample_count} />
                    <Row label="Annotation records" value={dataset.annotation_count} />
                    <Row label="Valid media references" value={dataset.media_count} />
                    <Row label="Missing media" value={dataset.missing_files} />
                    <div className="pt-1">
                      <StatusBadge
                        kind="dataset"
                        value={dataset.audit_status ?? (dataset.available ? "validated" : "unavailable")}
                      />
                    </div>
                    {dataset.tasks && dataset.tasks.length > 0 ? (
                      <div className="flex flex-wrap gap-1 pt-1">
                        {dataset.tasks.map((task) => (
                          <Badge key={task} variant="accent" className="text-[10px]">
                            {humanizeEnum(task)}
                          </Badge>
                        ))}
                      </div>
                    ) : null}
                  </>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle>Evaluation Notes</CardTitle>
              </CardHeader>
              <CardContent className="text-xs leading-relaxed text-muted-foreground">
                <p>{benchmark?.notes ?? "No evaluation notes were reported."}</p>
                <p className="mt-2">
                  Original / replacement categories, mask availability, distractor rejection, counterfactual
                  consistency, false-positive grounding, mask IoU and Dice are shown only when the evaluation
                  artifact provides them.
                </p>
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader className="pb-2">
                <CardTitle>Segmentation & Grounding Metrics</CardTitle>
              </CardHeader>
              <CardContent>
                {!grounding || Object.keys(grounding).length === 0 ? (
                  <EmptyState
                    title="Not Evaluated"
                    description="No segmentation/grounding metric artifact found. Run the HalluSegBench evaluation job to populate this section."
                    compact
                  />
                ) : (
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(grounding).map(([key, value]) => (
                      <div
                        key={key}
                        className="flex items-center justify-between rounded-md border border-border bg-surface-muted/30 px-3 py-2"
                      >
                        <span className="truncate text-[11px] text-muted-foreground">{humanizeEnum(key)}</span>
                        <span className="ml-2 shrink-0 font-mono text-xs tabular-nums text-foreground">
                          {value.toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle>Reported Splits & Breakdowns</CardTitle>
              </CardHeader>
              <CardContent>
                {!benchmark?.splits || Object.keys(benchmark.splits).length === 0 ? (
                  <EmptyState
                    title="Not Evaluated"
                    description="No split-level breakdown artifact found."
                    compact
                  />
                ) : (
                  <div className="grid grid-cols-2 gap-2">
                    {Object.entries(benchmark.splits).map(([key, value]) => (
                      <div
                        key={key}
                        className="flex items-center justify-between rounded-md border border-border bg-surface-muted/30 px-3 py-2"
                      >
                        <span className="truncate text-[11px] text-muted-foreground">{humanizeEnum(key)}</span>
                        <span className="ml-2 shrink-0 font-mono text-xs tabular-nums text-foreground">
                          {value.toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>

          <p className="px-1 text-[10px] text-muted-foreground">
            Official benchmark scores are withheld unless the official evaluation protocol (or a certified
            compatible subset) was executed.
          </p>
        </div>
      </QueryState>
    </div>
  );
}

function Row({ label, value, children }: { label: string; value?: string | number | null; children?: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-2 text-xs">
      <span className="text-muted-foreground">{label}</span>
      {children ?? (
        <span className="font-mono tabular-nums text-foreground">
          {value === null || value === undefined ? "—" : value}
        </span>
      )}
    </div>
  );
}
