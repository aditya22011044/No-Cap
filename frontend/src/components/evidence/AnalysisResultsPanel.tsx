import {
  ChevronRight,
  ClipboardList,
  Gauge as GaugeIcon,
  Info,
  Quote,
  RefreshCcw,
  Sparkles,
  TriangleAlert,
} from "lucide-react";
import type { ReactNode } from "react";
import { cn, formatDuration, formatPercent, humanizeEnum } from "@/lib/utils";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { EmptyState } from "@/components/common/EmptyState";
import { VerdictBadge } from "./VerdictBadge";
import { ClaimCard } from "./ClaimCard";
import { EvidenceList } from "./EvidenceList";
import { CorrectedResponse } from "./CorrectedResponse";
import type { AnalysisResponse } from "@/types";

export interface AnalysisResultsPanelProps {
  result: AnalysisResponse | null;
  selectedClaimId?: string | null;
  onSelectClaim?: (claimId: string) => void;
  selectedEvidenceId?: string | null;
  onSelectEvidence?: (evidenceId: string) => void;
  onSeek?: (seconds: number) => void;
  className?: string;
}

/** Right-hand results rail shared by the image / video / claim workspaces. */
export function AnalysisResultsPanel({
  result,
  selectedClaimId,
  onSelectClaim,
  selectedEvidenceId,
  onSelectEvidence,
  onSeek,
  className,
}: AnalysisResultsPanelProps) {
  if (!result) {
    return (
      <EmptyState
        title="No analysis"
        description="Submit a verification request to see the verdict, claims, evidence and corrected response."
        className={className}
      />
    );
  }

  const uncertainty = result.uncertainty ?? null;
  const abstained = uncertainty?.abstention ?? uncertainty?.abstain ?? null;

  return (
    <div className={cn("space-y-3", className)}>
      {/* Overall verdict */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <ClipboardList className="h-3.5 w-3.5 text-accent" />
            Overall Verdict
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <div className="flex items-center justify-between gap-3">
            <VerdictBadge verdict={result.overall_verdict ?? null} />
            {result.overall_verdict === "CONTRADICTED" ? (
              <span className="gothic-stamp border-contradicted px-2 py-0.5 text-[8.5px] text-contradicted">
                Hallucination
              </span>
            ) : result.overall_verdict === "SUPPORTED" ? (
              <span className="gothic-stamp border-supported px-2 py-0.5 text-[8.5px] text-supported">
                Grounded
              </span>
            ) : null}
          </div>
          <div className="flex flex-wrap gap-1.5 text-[11px] text-muted-foreground">
            <Badge variant="outline">{result.media_type ?? "—"}</Badge>
            <Badge variant="outline">{result.status}</Badge>
            {result.processing_time_ms !== null && result.processing_time_ms !== undefined ? (
              <Badge variant="muted">{formatDuration(result.processing_time_ms)}</Badge>
            ) : null}
            <Badge variant="muted">{result.claims.length} claims</Badge>
          </div>
          {abstained ? (
            <div className="flex items-start gap-2 rounded-md border border-insufficient/40 bg-insufficient/5 p-2.5">
              <TriangleAlert className="mt-0.5 h-3.5 w-3.5 text-insufficient" />
              <p className="text-xs text-muted-foreground">
                The system abstained from a definitive verdict
                {uncertainty?.recommended_clarification
                  ? `. Recommended clarification: ${uncertainty.recommended_clarification}`
                  : "."}
              </p>
            </div>
          ) : null}
        </CardContent>
      </Card>

      {/* Verification summary */}
      {result.summary ? (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <ClipboardList className="h-3.5 w-3.5 text-accent" />
              Verification Summary
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2">
            <div className="grid grid-cols-2 gap-2">
              <StatBox label="Total" value={result.summary.total_claims} />
              <StatBox label="Supported" value={result.summary.supported_claims} tone="text-supported" />
              <StatBox
                label="Contradicted"
                value={result.summary.contradicted_claims}
                tone="text-contradicted"
              />
              <StatBox
                label="Insufficient"
                value={result.summary.insufficient_evidence_claims}
                tone="text-insufficient"
              />
            </div>
            {result.summary.hallucination_rate !== undefined &&
            result.summary.hallucination_rate !== null ? (
              <MetricRow
                label="Contradicted claim rate"
                value={formatPercent(result.summary.hallucination_rate)}
              />
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Question / original response */}
      {result.question || result.original_response ? (
        <Card>
          <CardContent className="space-y-3 p-4">
            {result.question ? (
              <ReadOnly label="Question" icon={<Quote className="h-3 w-3" />}>
                {result.question}
              </ReadOnly>
            ) : null}
            {result.original_response ? (
              <ReadOnly label="Original response" icon={<Quote className="h-3 w-3" />}>
                {result.original_response}
              </ReadOnly>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      {/* Claims */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle>Claim-by-Claim Results</CardTitle>
        </CardHeader>
        <CardContent>
          {result.claims.length === 0 ? (
            <EmptyState
              title="No claims extracted"
              description="No decomposable claims were produced for this input."
              compact
            />
          ) : (
            <div className="space-y-2">
              {result.claims.map((claim, index) => (
                <ClaimCard
                  key={claim.claim_id}
                  claim={claim}
                  index={index}
                  selected={selectedClaimId === claim.claim_id}
                  onSelect={onSelectClaim}
                />
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Hallucination categories */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle>Hallucination Categories</CardTitle>
        </CardHeader>
        <CardContent>
          {result.hallucination_categories.length === 0 ? (
            <p className="text-xs text-muted-foreground">
              No hallucination categories were flagged for this analysis.
            </p>
          ) : (
            <div className="flex flex-wrap gap-1.5">
              {result.hallucination_categories.map((category) => (
                <Badge key={category} variant="contradicted">
                  {humanizeEnum(category)}
                </Badge>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Evidence references */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle>Evidence References</CardTitle>
        </CardHeader>
        <CardContent>
          <EvidenceList
            evidence={result.evidence}
            selectedId={selectedEvidenceId}
            onSelect={onSelectEvidence}
            onSeek={onSeek}
          />
        </CardContent>
      </Card>

      {/* Uncertainty */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <GaugeIcon className="h-3.5 w-3.5 text-accent" />
            Confidence & Uncertainty
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-2">
          {!uncertainty ? (
            <p className="text-xs text-muted-foreground">No uncertainty estimate was produced.</p>
          ) : (
            <>
              <MetricRow label="Calibrated confidence" value={formatPercent(uncertainty.calibrated_confidence)} />
              <MetricRow label="Raw confidence" value={formatPercent(uncertainty.raw_confidence)} />
              <MetricRow label="Evidence coverage" value={formatPercent(uncertainty.evidence_coverage)} />
              <MetricRow label="Model disagreement" value={formatPercent(uncertainty.model_disagreement)} />
              <MetricRow
                label="Answerability"
                value={uncertainty.answerability ? humanizeEnum(uncertainty.answerability) : "—"}
              />
              {uncertainty.explanation ? (
                <p className="pt-1 text-xs leading-relaxed text-muted-foreground">
                  {uncertainty.explanation}
                </p>
              ) : null}
            </>
          )}
        </CardContent>
      </Card>

      {/* Corrected response */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle>Corrected Response</CardTitle>
        </CardHeader>
        <CardContent>
          <CorrectedResponse corrected={result.corrected_response} />
        </CardContent>
      </Card>

      {/* Re-verification */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="flex items-center gap-2">
            <RefreshCcw className="h-3.5 w-3.5 text-accent" />
            Re-verification
          </CardTitle>
        </CardHeader>
        <CardContent>
          {!result.reverification ? (
            <p className="text-xs text-muted-foreground">
              Re-verification was not performed for this analysis.
            </p>
          ) : (
            <div className="space-y-2">
              <VerdictBadge verdict={result.reverification.verdict} />
              <div className="flex flex-wrap gap-2">
                <MetricRow
                  label="Confidence"
                  value={formatPercent(result.reverification.confidence)}
                />
                {result.reverification.improved !== null &&
                result.reverification.improved !== undefined ? (
                  <Badge variant={result.reverification.improved ? "supported" : "muted"}>
                    {result.reverification.improved ? "Improved" : "Not improved"}
                  </Badge>
                ) : null}
              </div>
              {result.reverification.notes ? (
                <p className="text-xs leading-relaxed text-muted-foreground">
                  {result.reverification.notes}
                </p>
              ) : null}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Provenance */}
      {(Object.keys(result.model_versions ?? {}).length > 0 ||
        (result.models_used?.length ?? 0) > 0 ||
        (result.models_skipped?.length ?? 0) > 0 ||
        (result.limitations?.length ?? 0) > 0 ||
        (result.agent_trace?.length ?? 0) > 0) ? (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="flex items-center gap-2">
              <Info className="h-3.5 w-3.5 text-accent" />
              Provenance & Limitations
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {Object.keys(result.model_versions ?? {}).length > 0 ? (
              <div className="space-y-1">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Model versions
                </p>
                {Object.entries(result.model_versions ?? {}).map(([name, version]) => (
                  <div key={name} className="flex items-center justify-between text-xs">
                    <span className="text-muted-foreground">{name}</span>
                    <span className="font-mono">{version}</span>
                  </div>
                ))}
              </div>
            ) : null}

            {result.models_used && result.models_used.length > 0 ? (
              <>
                <Separator />
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Models used
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {result.models_used.map((model) => (
                      <Badge key={model} variant="outline">
                        {model}
                      </Badge>
                    ))}
                  </div>
                </div>
              </>
            ) : null}

            {result.models_skipped && result.models_skipped.length > 0 ? (
              <>
                <Separator />
                <div className="space-y-1.5">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Models skipped
                  </p>
                  <ul className="space-y-0.5">
                    {result.models_skipped.map((model) => (
                      <li
                        key={model.capability}
                        className="flex items-start justify-between gap-3 text-xs"
                      >
                        <span className="font-mono text-muted-foreground">{model.capability}</span>
                        <span className="text-right text-muted-foreground">{model.reason}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </>
            ) : null}

            {result.agent_trace && result.agent_trace.length > 0 ? (
              <>
                <Separator />
                <div className="space-y-1">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Agent trace
                  </p>
                  <ol className="space-y-1">
                    {result.agent_trace.map((step, i) => (
                      <li key={`${step.step}-${i}`} className="flex items-center gap-2 text-xs">
                        <ChevronRight className="h-3 w-3 text-accent" />
                        <span className="font-mono text-muted-foreground">{step.step}</span>
                        <span className="text-foreground">{step.tool ?? step.action ?? "step"}</span>
                        {step.status ? (
                          <Badge variant="outline" className="text-[10px]">
                            {step.status}
                          </Badge>
                        ) : null}
                      </li>
                    ))}
                  </ol>
                </div>
              </>
            ) : null}

            {result.limitations && result.limitations.length > 0 ? (
              <>
                <Separator />
                <div className="space-y-1">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Limitations
                  </p>
                  <ul className="list-inside list-disc space-y-0.5 text-xs text-muted-foreground">
                    {result.limitations.map((limitation, i) => (
                      <li key={i}>{limitation}</li>
                    ))}
                  </ul>
                </div>
              </>
            ) : null}
          </CardContent>
        </Card>
      ) : null}

      <p className="flex items-center gap-1.5 px-1 text-[10px] text-muted-foreground">
        <Sparkles className="h-3 w-3" />
        Analysis ID · <span className="font-mono">{result.analysis_id}</span>
      </p>
    </div>
  );
}

function ReadOnly({
  label,
  icon,
  children,
}: {
  label: string;
  icon: ReactNode;
  children: ReactNode;
}) {
  return (
    <div className="space-y-1">
      <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
        {icon}
        {label}
      </p>
      <p className="whitespace-pre-wrap text-xs leading-relaxed text-foreground">{children}</p>
    </div>
  );
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono tabular-nums text-foreground">{value}</span>
    </div>
  );
}

function StatBox({ label, value, tone }: { label: string; value: number; tone?: string }) {
  return (
    <div className="rounded-md border border-border/60 bg-muted/20 px-2.5 py-2">
      <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
        {label}
      </p>
      <p className={cn("font-mono text-lg tabular-nums", tone ?? "text-foreground")}>{value}</p>
    </div>
  );
}
