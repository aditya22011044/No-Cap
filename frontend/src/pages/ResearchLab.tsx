import { Beaker, Cpu, FlaskConical, LineChart as LineChartIcon, SlidersHorizontal, Table2 } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { StatusBadge } from "@/components/ui/status-badge";
import { ConfusionMatrix } from "@/components/charts/ConfusionMatrix";
import { PerClassF1 } from "@/components/charts/PerClassF1";
import { MultiLabelF1 } from "@/components/charts/MultiLabelF1";
import { LossCurve } from "@/components/charts/LossCurve";
import { LatencyChart } from "@/components/charts/LatencyChart";
import { DistributionChart } from "@/components/charts/DistributionChart";
import { ReliabilityDiagram } from "@/components/charts/ReliabilityDiagram";
import { RiskCoverageCurve } from "@/components/charts/RiskCoverageCurve";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { useResearchMetrics, useCalibration, useAblation, useBenchmarks } from "@/hooks/useResearch";
import { formatDateTime, humanizeEnum } from "@/lib/utils";
import type { AblationRow, ModelComparisonRow } from "@/types";

export default function ResearchLab() {
  const metrics = useResearchMetrics();

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Research"
        title="Research Lab"
        description="Model comparisons, evaluation metrics, calibration, ablations and efficiency artifacts. Missing artifacts render as “Not Evaluated” — no chart data is ever synthesised."
        actions={
          metrics.data?.generated_at ? (
            <Badge variant="outline" className="gap-1.5">
              <Beaker className="h-3 w-3" /> Generated {formatDateTime(metrics.data.generated_at)}
            </Badge>
          ) : undefined
        }
      />

      <QueryState
        isLoading={metrics.isLoading}
        isError={metrics.isError}
        error={metrics.error}
        onRetry={() => void metrics.refetch()}
        skeletonRows={5}
        isEmpty={false}
      >
        <Tabs defaultValue="overview">
          <TabsList className="flex-wrap">
            <TabsTrigger value="overview">Overview</TabsTrigger>
            <TabsTrigger value="evaluation">Evaluation</TabsTrigger>
            <TabsTrigger value="training">Training</TabsTrigger>
            <TabsTrigger value="calibration">Calibration</TabsTrigger>
            <TabsTrigger value="ablation">Ablation</TabsTrigger>
            <TabsTrigger value="benchmarks">Benchmarks</TabsTrigger>
            <TabsTrigger value="efficiency">Efficiency</TabsTrigger>
            <TabsTrigger value="distributions">Distributions</TabsTrigger>
            <TabsTrigger value="errors">Error Analysis</TabsTrigger>
          </TabsList>

          <TabsContent value="overview">
            <OverviewTab generatedAt={metrics.data?.generated_at ?? null} />
          </TabsContent>

          <TabsContent value="evaluation">
            <EvaluationTab />
          </TabsContent>

          <TabsContent value="training">
            <TrainingTab />
          </TabsContent>

          <TabsContent value="calibration">
            <CalibrationTab />
          </TabsContent>

          <TabsContent value="ablation">
            <AblationTab />
          </TabsContent>

          <TabsContent value="benchmarks">
            <BenchmarksTab />
          </TabsContent>

          <TabsContent value="efficiency">
            <EfficiencyTab />
          </TabsContent>

          <TabsContent value="distributions">
            <DistributionsTab />
          </TabsContent>

          <TabsContent value="errors">
            <ErrorsTab />
          </TabsContent>
        </Tabs>
      </QueryState>
    </div>
  );
}

function OverviewTab({ generatedAt }: { generatedAt: string | null }) {
  const metrics = useResearchMetrics();
  const data = metrics.data;
  const grounding = data?.grounding_metrics ?? null;
  const comparison = data?.model_comparison ?? null;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <Table2 className="h-3.5 w-3.5 text-accent" /> Model Comparison
          </CardTitle>
        </CardHeader>
        <CardContent>
          {!comparison || comparison.length === 0 ? (
            <EmptyState
              title="Not Evaluated"
              description="No model comparison artifact found. Run the evaluation notebook to populate this table."
              compact
            />
          ) : (
            <ComparisonTable rows={comparison} />
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader className="pb-2">
          <CardTitle>Grounding Metrics</CardTitle>
        </CardHeader>
        <CardContent>
          {!grounding || Object.keys(grounding).length === 0 ? (
            <EmptyState title="Not Evaluated" description="No grounding metric artifact found." compact />
          ) : (
            <MetricRecord record={grounding} />
          )}
        </CardContent>
      </Card>

      <p className="px-1 text-[10px] text-muted-foreground">
        {generatedAt ? `Aggregate metrics generated ${formatDateTime(generatedAt)}.` : "No aggregate metrics artifact reported."}
      </p>
    </div>
  );
}

function ComparisonTable({ rows }: { rows: ModelComparisonRow[] }) {
  const metricKeys = Array.from(
    new Set(rows.flatMap((row) => Object.keys(row).filter((key) => key !== "model"))),
  );

  return (
    <div className="overflow-x-auto">
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Model</TableHead>
            {metricKeys.map((key) => (
              <TableHead key={key} className="text-right">
                {humanizeEnum(key)}
              </TableHead>
            ))}
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((row, index) => (
            <TableRow key={`${row.model}-${index}`}>
              <TableCell className="font-medium text-foreground">{row.model}</TableCell>
              {metricKeys.map((key) => {
                const value = row[key];
                return (
                  <TableCell key={key} className="text-right font-mono tabular-nums text-muted-foreground">
                    {typeof value === "number" ? value.toFixed(4) : value === null || value === undefined ? "—" : String(value)}
                  </TableCell>
                );
              })}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function EvaluationTab() {
  const metrics = useResearchMetrics();
  const data = metrics.data;
  const matrices = Object.entries(data?.confusion_matrices ?? {});
  const perClass = Object.entries(data?.per_class_f1 ?? {});
  const multiLabel = Object.entries(data?.multi_label_metrics ?? {});

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        {matrices.length === 0 ? (
          <ConfusionMatrix />
        ) : (
          matrices.map(([name, value]) => (
            <ConfusionMatrix
              key={name}
              labels={value.labels}
              matrix={value.matrix}
              title={`${humanizeEnum(name)} Confusion Matrix`}
            />
          ))
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {perClass.length === 0 ? (
          <PerClassF1 />
        ) : (
          perClass.map(([name, value]) => (
            <PerClassF1 key={name} data={value} title={`${humanizeEnum(name)} · Per-Class F1`} />
          ))
        )}
      </div>

      <div className="grid gap-4 lg:grid-cols-2">
        {multiLabel.length === 0 ? (
          <MultiLabelF1 />
        ) : (
          multiLabel.map(([name, value]) => (
            <MultiLabelF1 key={name} data={value} title={`${humanizeEnum(name)} · Multi-Label F1`} />
          ))
        )}
      </div>
    </div>
  );
}

function TrainingTab() {
  const metrics = useResearchMetrics();
  const curves = Object.entries(metrics.data?.loss_curves ?? {});

  if (curves.length === 0) {
    return <LossCurve />;
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {curves.map(([name, points]) => (
        <LossCurve key={name} data={points} title={`${humanizeEnum(name)} · Loss`} />
      ))}
    </div>
  );
}

function CalibrationTab() {
  const calibration = useCalibration();
  const data = calibration.data;

  return (
    <QueryState
      isLoading={calibration.isLoading}
      isError={calibration.isError}
      error={calibration.error}
      onRetry={() => void calibration.refetch()}
      skeletonRows={4}
      isEmpty={false}
    >
      <div className="space-y-4">
        <div className="grid gap-4 lg:grid-cols-2">
          <ReliabilityDiagram
            data={data?.reliability ? Object.values(data.reliability)[0] ?? null : null}
            ece={data?.ece ? Object.values(data.ece)[0] ?? null : null}
            description={data?.method ? `Calibration method: ${data.method}` : undefined}
          />
          <RiskCoverageCurve
            data={data?.risk_coverage ? Object.values(data.risk_coverage)[0] ?? null : null}
          />
        </div>

        <div className="grid gap-4 lg:grid-cols-2">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Expected Calibration Error</CardTitle>
            </CardHeader>
            <CardContent>
              {!data?.ece || Object.keys(data.ece).length === 0 ? (
                <p className="text-xs text-muted-foreground">Not Evaluated.</p>
              ) : (
                <MetricRecord record={data.ece} />
              )}
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Brier Score</CardTitle>
            </CardHeader>
            <CardContent>
              {!data?.brier || Object.keys(data.brier).length === 0 ? (
                <p className="text-xs text-muted-foreground">Not Evaluated.</p>
              ) : (
                <MetricRecord record={data.brier} />
              )}
            </CardContent>
          </Card>
        </div>

        {data?.notes ? (
          <p className="px-1 text-[11px] text-muted-foreground">{data.notes}</p>
        ) : null}
      </div>
    </QueryState>
  );
}

function AblationTab() {
  const ablation = useAblation();
  const rows = ablation.data?.rows ?? [];
  const metricKeys = Array.from(
    new Set(rows.flatMap((row: AblationRow) => Object.keys(row.metrics))),
  );

  return (
    <QueryState
      isLoading={ablation.isLoading}
      isError={ablation.isError}
      error={ablation.error}
      onRetry={() => void ablation.refetch()}
      isEmpty={!ablation.isLoading && rows.length === 0}
      emptyTitle="Not Evaluated"
      emptyDescription="No ablation artifact found. Run the ablation experiments to populate this study."
    >
      <div className="space-y-4">
        {ablation.data?.baseline ? (
          <Badge variant="outline" className="gap-1.5">
            <SlidersHorizontal className="h-3 w-3" /> Baseline: {ablation.data.baseline}
          </Badge>
        ) : null}
        <div className="overflow-x-auto">
          <Table>
            <TableHeader>
              <TableRow>
                <TableHead>Configuration</TableHead>
                {metricKeys.map((key) => (
                  <TableHead key={key} className="text-right">
                    {humanizeEnum(key)}
                  </TableHead>
                ))}
                <TableHead>Notes</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {rows.map((row) => (
                <TableRow key={row.name}>
                  <TableCell className="font-medium text-foreground">{row.name}</TableCell>
                  {metricKeys.map((key) => (
                    <TableCell key={key} className="text-right font-mono tabular-nums text-muted-foreground">
                      {row.metrics[key] !== undefined ? row.metrics[key].toFixed(4) : "—"}
                    </TableCell>
                  ))}
                  <TableCell className="text-xs text-muted-foreground">{row.notes ?? "—"}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      </div>
    </QueryState>
  );
}

function BenchmarksTab() {
  const benchmarks = useBenchmarks();
  const rows = benchmarks.data?.benchmarks ?? [];

  return (
    <QueryState
      isLoading={benchmarks.isLoading}
      isError={benchmarks.isError}
      error={benchmarks.error}
      onRetry={() => void benchmarks.refetch()}
      isEmpty={!benchmarks.isLoading && rows.length === 0}
      emptyTitle="Not Evaluated"
      emptyDescription="No benchmark artifact found. Run the benchmark evaluation jobs to populate this table."
    >
      <Table>
        <TableHeader>
          <TableRow>
            <TableHead>Dataset</TableHead>
            <TableHead>Protocol</TableHead>
            <TableHead>Metric</TableHead>
            <TableHead className="text-right">Baseline</TableHead>
            <TableHead className="text-right">NO-CAP AI</TableHead>
            <TableHead>Status</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {rows.map((row) => (
            <TableRow key={`${row.dataset}-${row.protocol ?? "default"}`}>
              <TableCell className="font-medium text-foreground">{row.dataset}</TableCell>
              <TableCell>
                <Badge variant={row.protocol === "custom" ? "insufficient" : "outline"} className="text-[10px]">
                  {row.protocol === "custom" ? "Custom (not official)" : "Official"}
                </Badge>
              </TableCell>
              <TableCell className="text-xs text-muted-foreground">{row.metric ?? "—"}</TableCell>
              <TableCell className="text-right font-mono tabular-nums text-muted-foreground">
                {row.baseline === null || row.baseline === undefined ? "—" : row.baseline.toFixed(4)}
              </TableCell>
              <TableCell className="text-right font-mono tabular-nums text-foreground">
                {row.nocap === null || row.nocap === undefined ? "—" : row.nocap.toFixed(4)}
              </TableCell>
              <TableCell>
                <StatusBadge kind="generic" value={row.available ? "Evaluated" : "Not Evaluated"} />
              </TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </QueryState>
  );
}

function EfficiencyTab() {
  const metrics = useResearchMetrics();
  const latency = metrics.data?.latency ?? null;
  const gpu = metrics.data?.gpu_memory ?? null;

  return (
    <div className="space-y-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <LatencyChart data={latency} />
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <Cpu className="h-3.5 w-3.5 text-accent" /> GPU Memory
            </CardTitle>
          </CardHeader>
          <CardContent>
            {!gpu || gpu.length === 0 ? (
              <p className="text-xs text-muted-foreground">Not Evaluated.</p>
            ) : (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>Model</TableHead>
                    <TableHead className="text-right">Peak</TableHead>
                    <TableHead className="text-right">Reserved</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {gpu.map((row) => (
                    <TableRow key={row.model}>
                      <TableCell className="text-foreground">{row.model}</TableCell>
                      <TableCell className="text-right font-mono text-muted-foreground">
                        {row.peak_mb === null || row.peak_mb === undefined ? "—" : `${row.peak_mb.toFixed(0)} MB`}
                      </TableCell>
                      <TableCell className="text-right font-mono text-muted-foreground">
                        {row.reserved_mb === null || row.reserved_mb === undefined ? "—" : `${row.reserved_mb.toFixed(0)} MB`}
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <FlaskConical className="h-3.5 w-3.5 text-accent" /> Experiment Configurations
          </CardTitle>
        </CardHeader>
        <CardContent>
          {!metrics.data?.experiment_configs || metrics.data.experiment_configs.length === 0 ? (
            <p className="text-xs text-muted-foreground">No experiment configuration artifact found.</p>
          ) : (
            <ul className="space-y-2">
              {metrics.data.experiment_configs.map((config, index) => (
                <li key={index} className="rounded-md border border-border bg-surface-muted/30 p-3">
                  <pre className="overflow-x-auto whitespace-pre-wrap break-all font-mono text-[10px] text-muted-foreground">
                    {JSON.stringify(config, null, 2)}
                  </pre>
                </li>
              ))}
            </ul>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

function DistributionsTab() {
  const metrics = useResearchMetrics();
  const distributions = Object.entries(metrics.data?.dataset_distributions ?? {});

  if (distributions.length === 0) {
    return <DistributionChart />;
  }

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      {distributions.map(([name, points]) => (
        <DistributionChart key={name} data={points} title={`${humanizeEnum(name)} Distribution`} />
      ))}
    </div>
  );
}

function ErrorsTab() {
  const metrics = useResearchMetrics();
  const errors = metrics.data?.error_analysis ?? null;

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2">
          <LineChartIcon className="h-3.5 w-3.5 text-accent" /> Error Analysis
        </CardTitle>
      </CardHeader>
      <CardContent>
        {!errors || errors.length === 0 ? (
          <EmptyState
            title="Not Evaluated"
            description="No error analysis artifact found. Run the evaluation notebook to populate this view."
            compact
          />
        ) : (
          <ul className="space-y-1.5">
            {errors.map((item, index) => (
              <li
                key={`${item.category}-${index}`}
                className="flex items-start justify-between gap-3 rounded-md border border-border bg-surface-muted/30 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="text-xs font-medium text-foreground">{humanizeEnum(item.category)}</p>
                  <p className="text-[11px] text-muted-foreground">{item.detail}</p>
                </div>
                <div className="flex shrink-0 items-center gap-1.5">
                  {item.count !== null && item.count !== undefined ? (
                    <Badge variant="muted" className="font-mono text-[10px]">
                      {item.count}
                    </Badge>
                  ) : null}
                  {item.analysis_id ? (
                    <span className="font-mono text-[10px] text-muted-foreground">{item.analysis_id}</span>
                  ) : null}
                </div>
              </li>
            ))}
          </ul>
        )}
      </CardContent>
    </Card>
  );
}

function MetricRecord({ record }: { record: Record<string, number> }) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:grid-cols-3">
      {Object.entries(record).map(([key, value]) => (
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
  );
}
