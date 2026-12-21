import * as React from "react";
import { ArrowRight, Play, ShieldCheck, Sparkles, Workflow } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { VerdictBadge } from "@/components/evidence/VerdictBadge";
import { CorrectedResponse } from "@/components/evidence/CorrectedResponse";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { FileField } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import { formatDuration, formatPercent } from "@/lib/utils";
import { verdictCounts } from "@/store/analysisStore";
import type { AnalysisResponse } from "@/types";

type Mode = "reactive" | "proactive";

interface ModeMetrics {
  claims: number;
  hallucinationCategories: number;
  supported: number;
  contradicted: number;
  insufficient: number;
  coverage: number | null;
  abstained: boolean | null;
  corrected: boolean | null;
  latency: number | null;
  toolCalls: number | null;
  improved: boolean | null;
}

function computeMetrics(result: AnalysisResponse | null): ModeMetrics | null {
  if (!result) return null;
  const counts = verdictCounts(result);
  const corrected = result.corrected_response;
  const correctedChanged =
    corrected && typeof corrected === "object" ? corrected.changed ?? null : null;
  return {
    claims: result.claims.length,
    hallucinationCategories: result.hallucination_categories.length,
    supported: counts.SUPPORTED,
    contradicted: counts.CONTRADICTED,
    insufficient: counts.INSUFFICIENT_EVIDENCE,
    coverage: result.uncertainty?.evidence_coverage ?? null,
    abstained: result.uncertainty?.abstention ?? result.uncertainty?.abstain ?? null,
    corrected: correctedChanged,
    latency: result.processing_time_ms ?? null,
    toolCalls: result.agent_trace ? result.agent_trace.length : null,
    improved: result.reverification ? result.reverification.improved ?? null : null,
  };
}

export default function HallucinationPrevention() {
  const [file, setFile] = React.useState<File | null>(null);
  const [question, setQuestion] = React.useState("");
  const [running, setRunning] = React.useState<Mode | null>(null);
  const [error, setError] = React.useState<string | null>(null);
  const [reactive, setReactive] = React.useState<AnalysisResponse | null>(null);
  const [proactive, setProactive] = React.useState<AnalysisResponse | null>(null);

  const run = async (mode: Mode) => {
    setRunning(mode);
    setError(null);
    try {
      let fileId: string | undefined;
      if (file) fileId = (await api.uploadImage(file)).file_id;
      const payload = { file_id: fileId, question: question.trim() || undefined };
      const response = await runAnalysis(() =>
        mode === "reactive" ? api.reactive(payload) : api.proactive(payload),
      );
      if (mode === "reactive") setReactive(response);
      else setProactive(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Generation failed.");
    } finally {
      setRunning(null);
    }
  };

  const reactiveMetrics = computeMetrics(reactive);
  const proactiveMetrics = computeMetrics(proactive);

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Lab"
        title="Hallucination Prevention"
        description="Compare the reactive (generate → verify → correct → reverify) and proactive (extract → retrieve → grounded generate → verify) pipelines against the same input. Neither mode is assumed superior."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <ShieldCheck className="h-3.5 w-3.5 text-accent" /> Generation Input
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <FileField
              id="prevention-image"
              label="Image"
              accept="image/jpeg,image/png,image/webp"
              file={file}
              onFile={setFile}
              hint="Ground the generation in an image…"
            />

            <div className="space-y-1.5">
              <label
                htmlFor="prevention-question"
                className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground"
              >
                Question
              </label>
              <Textarea
                id="prevention-question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. What is the person doing in this scene?"
                className="min-h-[56px]"
              />
            </div>

            <Separator />

            <div className="space-y-2">
              <Pipeline
                label="Reactive"
                steps={["Generate", "Verify", "Correct", "Reverify"]}
              />
              <Pipeline
                label="Proactive"
                steps={["Extract evidence", "Retrieve evidence", "Grounded generate", "Verify"]}
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <Button
                variant="metallic"
                className="gap-2"
                onClick={() => void run("reactive")}
                loading={running === "reactive"}
                disabled={running !== null}
              >
                <Play className="h-3.5 w-3.5" /> Reactive
              </Button>
              <Button
                variant="metallic"
                className="gap-2"
                onClick={() => void run("proactive")}
                loading={running === "proactive"}
                disabled={running !== null}
              >
                <Play className="h-3.5 w-3.5" /> Proactive
              </Button>
            </div>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">
                  Running {running} pipeline…
                </span>
                <Progress indeterminate />
              </div>
            ) : null}

            {error ? (
              <div className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2.5">
                <p className="text-xs text-contradicted">{error}</p>
              </div>
            ) : null}
          </CardContent>
        </Card>

        <div className="space-y-4">
          <ComparisonTable reactive={reactiveMetrics} proactive={proactiveMetrics} />

          <div className="grid gap-3 md:grid-cols-2">
            <ModeResult title="Reactive" metrics={reactiveMetrics} result={reactive} />
            <ModeResult title="Proactive" metrics={proactiveMetrics} result={proactive} />
          </div>

          <p className="flex items-center gap-1.5 px-1 text-[10px] text-muted-foreground">
            <Sparkles className="h-3 w-3" />
            Metrics are computed only from artifacts the backend actually returned. Missing values are
            shown as “—” rather than estimated.
          </p>
        </div>
      </div>
    </div>
  );
}

function Pipeline({ label, steps }: { label: string; steps: string[] }) {
  return (
    <div className="rounded-md border border-border bg-surface-muted/30 p-2.5">
      <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
        <Workflow className="h-3 w-3" /> {label}
      </p>
      <p className="mt-1 flex flex-wrap items-center gap-1 text-[11px] text-foreground">
        {steps.map((step, i) => (
          <React.Fragment key={step}>
            <span>{step}</span>
            {i < steps.length - 1 ? <ArrowRight className="h-3 w-3 text-muted-foreground" /> : null}
          </React.Fragment>
        ))}
      </p>
    </div>
  );
}

function ComparisonTable({
  reactive,
  proactive,
}: {
  reactive: ModeMetrics | null;
  proactive: ModeMetrics | null;
}) {
  if (!reactive && !proactive) {
    return (
      <Card>
        <CardContent className="p-4">
          <EmptyState
            title="No mode comparison yet"
            description="Run the reactive and/or proactive pipeline to compare hallucination rate, evidence coverage, correction, abstention, latency and tool calls."
            compact
          />
        </CardContent>
      </Card>
    );
  }

  const rows: Array<{ label: string; value: (m: ModeMetrics) => string }> = [
    { label: "Claims extracted", value: (m) => String(m.claims) },
    { label: "Supported", value: (m) => String(m.supported) },
    { label: "Contradicted", value: (m) => String(m.contradicted) },
    { label: "Insufficient evidence", value: (m) => String(m.insufficient) },
    { label: "Hallucination categories", value: (m) => String(m.hallucinationCategories) },
    { label: "Evidence coverage", value: (m) => formatPercent(m.coverage) },
    { label: "Correction applied", value: (m) => (m.corrected === null ? "—" : m.corrected ? "Yes" : "No") },
    { label: "Abstention", value: (m) => (m.abstained === null ? "—" : m.abstained ? "Abstained" : "No") },
    { label: "Re-verification improved", value: (m) => (m.improved === null ? "—" : m.improved ? "Yes" : "No") },
    { label: "Tool calls", value: (m) => (m.toolCalls === null ? "—" : String(m.toolCalls)) },
    { label: "Latency", value: (m) => formatDuration(m.latency) },
  ];

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle>Mode Comparison</CardTitle>
      </CardHeader>
      <CardContent>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="border-b border-border">
                <th className="px-3 py-2 text-left text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Metric
                </th>
                <th className="px-3 py-2 text-right text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Reactive
                </th>
                <th className="px-3 py-2 text-right text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Proactive
                </th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.label} className="border-b border-border/60">
                  <td className="px-3 py-2 text-xs text-muted-foreground">{row.label}</td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-foreground">
                    {reactive ? row.value(reactive) : "—"}
                  </td>
                  <td className="px-3 py-2 text-right font-mono tabular-nums text-foreground">
                    {proactive ? row.value(proactive) : "—"}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </CardContent>
    </Card>
  );
}

function ModeResult({
  title,
  metrics,
  result,
}: {
  title: string;
  metrics: ModeMetrics | null;
  result: AnalysisResponse | null;
}) {
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle>{title} Output</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {!result ? (
          <p className="text-xs text-muted-foreground">Not yet run.</p>
        ) : (
          <>
            <VerdictBadge verdict={result.overall_verdict ?? null} />
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="muted">{metrics?.claims ?? 0} claims</Badge>
              {metrics && metrics.hallucinationCategories > 0 ? (
                <Badge variant="contradicted">{metrics.hallucinationCategories} categories</Badge>
              ) : null}
            </div>
            {result.original_response ? (
              <p className="whitespace-pre-wrap text-xs leading-relaxed text-foreground">
                {result.original_response}
              </p>
            ) : null}
            <CorrectedResponse corrected={result.corrected_response} />
          </>
        )}
      </CardContent>
    </Card>
  );
}
