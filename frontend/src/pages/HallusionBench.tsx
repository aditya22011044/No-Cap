import type { ReactNode } from "react";
import { Eye, Trophy } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { StatusBadge } from "@/components/ui/status-badge";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { useBenchmarks } from "@/hooks/useResearch";
import { useDatasets } from "@/hooks/useDatasets";
import { humanizeEnum } from "@/lib/utils";
import type { BenchmarkResult } from "@/types";

function isHallusion(value: string): boolean {
  return value.toLowerCase().includes("hallusion");
}

export default function HallusionBench() {
  const benchmarks = useBenchmarks();
  const datasets = useDatasets();

  const benchmark: BenchmarkResult | undefined = (benchmarks.data?.benchmarks ?? []).find((b) =>
    isHallusion(b.dataset),
  );
  const dataset = (datasets.data ?? []).find((d) => isHallusion(d.name));

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Research"
        title="HallusionBench"
        description="Visual illusion and language hallucination benchmark. Official protocols are used where compatible; custom protocols are labelled explicitly and never reported as official scores."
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
                  <Trophy className="h-3.5 w-3.5 text-accent" /> Benchmark Status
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
                        {benchmark.protocol === "custom" ? "Custom (not official)" : "Official"}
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
                    No HallusionBench result artifact was found.
                  </p>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle>Dataset Inventory</CardTitle>
              </CardHeader>
              <CardContent className="space-y-2">
                {!dataset ? (
                  <p className="text-xs text-muted-foreground">Dataset not present in the inventory.</p>
                ) : (
                  <>
                    <Row label="Total annotations" value={dataset.annotation_count} />
                    <Row label="Valid media references" value={dataset.media_count} />
                    <Row label="Validated samples" value={dataset.validated_sample_count} />
                    <Row label="Missing media" value={dataset.missing_files} />
                    <Row label="Corrupted media" value={dataset.corrupted_files} />
                    <div className="pt-1">
                      <StatusBadge
                        kind="dataset"
                        value={dataset.audit_status ?? (dataset.available ? "validated" : "unavailable")}
                      />
                    </div>
                  </>
                )}
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2">
                  <Eye className="h-3.5 w-3.5 text-accent" /> Evaluation Notes
                </CardTitle>
              </CardHeader>
              <CardContent className="space-y-2 text-xs leading-relaxed text-muted-foreground">
                <p>{benchmark?.notes ?? "No evaluation notes were reported."}</p>
                <p>
                  Failure breakdowns (visual reasoning, language hallucination, question consistency) and
                  failure examples are only shown when the evaluation artifact supplies them.
                </p>
              </CardContent>
            </Card>
          </div>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Reported Splits & Breakdowns</CardTitle>
            </CardHeader>
            <CardContent>
              {!benchmark?.splits || Object.keys(benchmark.splits).length === 0 ? (
                <EmptyState
                  title="Not Evaluated"
                  description="No split-level breakdown artifact found. Run the HallusionBench evaluation job to populate this section."
                  compact
                />
              ) : (
                <div className="grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-4">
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

          <p className="px-1 text-[10px] text-muted-foreground">
            NO-CAP AI does not claim benchmark superiority; results reflect only the executed evaluation.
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
