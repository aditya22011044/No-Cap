import * as React from "react";
import { Gauge, Play, ShieldQuestion } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ReliabilityDiagram } from "@/components/charts/ReliabilityDiagram";
import { RiskCoverageCurve } from "@/components/charts/RiskCoverageCurve";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { FileField } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import { formatPercent, humanizeEnum } from "@/lib/utils";
import { useCalibration } from "@/hooks/useResearch";
import type { AnalysisResponse } from "@/types";

export default function UncertaintyLab() {
  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [question, setQuestion] = React.useState("");
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<AnalysisResponse | null>(null);

  const calibration = useCalibration();

  React.useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleRun = async () => {
    if (!file && !previewUrl) return;
    setRunning(true);
    setError(null);
    try {
      let fileId: string | undefined;
      if (file) fileId = (await api.uploadImage(file)).file_id;
      const response = await runAnalysis(() =>
        api.reactive({ file_id: fileId, question: question.trim() || undefined }),
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  const uncertainty = result?.uncertainty ?? null;
  const abstained = uncertainty?.abstention ?? uncertainty?.abstain ?? null;
  const reliability = calibration.data?.reliability
    ? Object.values(calibration.data.reliability)[0]
    : null;
  const ece = calibration.data?.ece ? Object.values(calibration.data.ece)[0] : null;
  const riskCoverage = calibration.data?.risk_coverage
    ? Object.values(calibration.data.risk_coverage)[0]
    : null;

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Lab"
        title="Uncertainty Lab"
        description="Answerability, evidence coverage, model disagreement and abstention. All measures come from the verification runtime and calibration artifacts — nothing is synthesised."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Gauge className="h-3.5 w-3.5 text-accent" /> Probe
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <FileField
              id="uncertainty-image"
              label="Image"
              accept="image/jpeg,image/png,image/webp"
              file={file}
              onFile={setFile}
              hint="Choose an image…"
            />
            <div className="space-y-1.5">
              <label htmlFor="uncertainty-question" className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Question
              </label>
              <Textarea
                id="uncertainty-question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. Is the sign readable in this image?"
                className="min-h-[56px]"
              />
            </div>

            <Button
              className="w-full gap-2"
              onClick={() => void handleRun()}
              disabled={running || (!file && !previewUrl)}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Assess Uncertainty
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">Estimating uncertainty…</span>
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
          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Uncertainty Estimate</CardTitle>
            </CardHeader>
            <CardContent className="space-y-3">
              {!uncertainty ? (
                <EmptyState
                  title="No uncertainty estimate"
                  description="Run a probe to surface answerability, coverage and abstention."
                  compact
                />
              ) : (
                <>
                  <div className="flex flex-wrap items-center gap-2">
                    <Badge variant="accent">
                      {uncertainty.answerability ? humanizeEnum(uncertainty.answerability) : "Answerability not reported"}
                    </Badge>
                    {abstained !== null ? (
                      <Badge variant={abstained ? "insufficient" : "supported"}>
                        {abstained ? "Abstained" : "No abstention"}
                      </Badge>
                    ) : null}
                  </div>

                  <Separator />

                  <div className="grid gap-2 sm:grid-cols-2">
                    <MetricRow label="Calibrated confidence" value={formatPercent(uncertainty.calibrated_confidence)} />
                    <MetricRow label="Raw confidence" value={formatPercent(uncertainty.raw_confidence)} />
                    <MetricRow label="Evidence coverage" value={formatPercent(uncertainty.evidence_coverage)} />
                    <MetricRow label="Model disagreement" value={formatPercent(uncertainty.model_disagreement)} />
                  </div>

                  {uncertainty.image_quality && Object.keys(uncertainty.image_quality).length > 0 ? (
                    <>
                      <Separator />
                      <div className="space-y-2">
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                          Image quality indicators
                        </p>
                        {Object.entries(uncertainty.image_quality).map(([key, value]) => (
                          <div key={key} className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="text-muted-foreground">{humanizeEnum(key)}</span>
                              <span className="font-mono text-foreground">{value.toFixed(2)}</span>
                            </div>
                            <Progress value={value} />
                          </div>
                        ))}
                      </div>
                    </>
                  ) : null}

                  {uncertainty.recommended_clarification ? (
                    <div className="flex items-start gap-2 rounded-md border border-insufficient/40 bg-insufficient/5 p-2.5">
                      <ShieldQuestion className="mt-0.5 h-3.5 w-3.5 text-insufficient" />
                      <div>
                        <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                          Recommended clarification
                        </p>
                        <p className="text-xs text-foreground">{uncertainty.recommended_clarification}</p>
                      </div>
                    </div>
                  ) : null}

                  {uncertainty.explanation ? (
                    <p className="text-xs leading-relaxed text-muted-foreground">{uncertainty.explanation}</p>
                  ) : null}
                </>
              )}
            </CardContent>
          </Card>

          <div className="grid gap-4 md:grid-cols-2">
            <ReliabilityDiagram
              data={reliability}
              ece={ece}
              description={
                ece !== null && ece !== undefined
                  ? `Calibration artifact · ECE ${ece.toFixed(4)}`
                  : undefined
              }
            />
            <RiskCoverageCurve data={riskCoverage} />
          </div>
        </div>
      </div>
    </div>
  );
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between rounded-md border border-border bg-surface-muted/30 px-3 py-2 text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono tabular-nums text-foreground">{value}</span>
    </div>
  );
}
