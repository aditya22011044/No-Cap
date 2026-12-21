import * as React from "react";
import { FileCheck2, Play, Sparkles, Upload } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { AnalysisResultsPanel } from "@/components/evidence/AnalysisResultsPanel";
import { PageHeader } from "@/components/common/PageHeader";
import { SettingSlider, SettingSwitch } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import type { AnalysisResponse, VerificationSettings } from "@/types";

export default function ClaimVerification() {
  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [claim, setClaim] = React.useState("");
  const [context, setContext] = React.useState("");
  const [settings, setSettings] = React.useState<VerificationSettings>({
    verdict_threshold: 0.5,
    abstain_below_confidence: 0.45,
    require_evidence_for_support: true,
    use_calibrated_probabilities: true,
  });
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<AnalysisResponse | null>(null);
  const [selectedClaimId, setSelectedClaimId] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleVerify = async () => {
    if (!claim.trim()) return;
    setRunning(true);
    setError(null);
    try {
      let fileId: string | undefined;
      if (file) {
        const uploaded = await api.uploadImage(file);
        fileId = uploaded.file_id;
      }
      const response = await runAnalysis(() =>
        api.verifyClaim({
          claim: claim.trim(),
          context: context.trim() || undefined,
          file_id: fileId,
          settings,
        }),
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Verification failed.");
    } finally {
      setRunning(false);
    }
  };

  const boxes = React.useMemo(
    () => result?.boxes ?? (result?.evidence ?? []).map((e) => e.bbox).filter((b): b is NonNullable<typeof b> => Boolean(b)),
    [result],
  );

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Workspace"
        title="Claim Verification"
        description="Verify a free-text claim, optionally grounded against an image. The agent decomposes the claim, retrieves evidence and returns a calibrated verdict."
      />

      <div className="grid gap-4 xl:grid-cols-[360px_minmax(0,1fr)_400px]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <FileCheck2 className="h-3.5 w-3.5 text-accent" /> Claim Input
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="claim-text">Claim</Label>
              <Textarea
                id="claim-text"
                value={claim}
                onChange={(e) => setClaim(e.target.value)}
                placeholder="e.g. A dog is catching a frisbee in the park."
                className="min-h-[96px]"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="claim-context">Context (optional)</Label>
              <Textarea
                id="claim-context"
                value={context}
                onChange={(e) => setContext(e.target.value)}
                placeholder="Supporting context or the question the claim answers"
                className="min-h-[56px]"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="claim-image">Image (optional)</Label>
              <label
                htmlFor="claim-image"
                className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-dashed border-border bg-surface-muted/40 px-3 py-2.5 text-xs text-muted-foreground transition-colors hover:border-accent/50"
              >
                <span className="truncate">{file ? file.name : "Ground the claim in an image…"}</span>
                <Upload className="h-3.5 w-3.5" />
              </label>
              <input
                id="claim-image"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                className="hidden"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
            </div>

            <Separator />

            <div className="space-y-3">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Verification settings
              </p>
              <SettingSlider
                label="Verdict threshold"
                value={settings.verdict_threshold ?? 0.5}
                onChange={(v) => setSettings((s) => ({ ...s, verdict_threshold: v }))}
              />
              <SettingSlider
                label="Abstain below"
                value={settings.abstain_below_confidence ?? 0.45}
                onChange={(v) => setSettings((s) => ({ ...s, abstain_below_confidence: v }))}
              />
              <SettingSwitch
                label="Require evidence for support"
                checked={settings.require_evidence_for_support ?? true}
                onChange={(v) => setSettings((s) => ({ ...s, require_evidence_for_support: v }))}
              />
              <SettingSwitch
                label="Use calibrated probabilities"
                checked={settings.use_calibrated_probabilities ?? true}
                onChange={(v) => setSettings((s) => ({ ...s, use_calibrated_probabilities: v }))}
              />
            </div>

            <Button
              className="w-full gap-2"
              onClick={() => void handleVerify()}
              disabled={running || !claim.trim()}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Verify Claim
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">Running verification…</span>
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

        <div className="space-y-3">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle>Visual Evidence</CardTitle>
            </CardHeader>
            <CardContent>
              <ImageCanvas
                src={previewUrl}
                boxes={boxes}
                showMasks={false}
                emptyLabel="No image attached — verification will proceed against text evidence only"
              />
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-3 text-[11px] leading-relaxed text-muted-foreground">
              Overlays are only rendered for evidence the backend actually returned. When no image is
              supplied the agent relies on retrieved text evidence and its premise checks.
            </CardContent>
          </Card>
        </div>

        <div className="min-w-0">
          <AnalysisResultsPanel
            result={result}
            selectedClaimId={selectedClaimId}
            onSelectClaim={(id) => setSelectedClaimId(id === selectedClaimId ? null : id)}
          />
        </div>
      </div>

      <p className="flex items-center gap-1.5 px-1 text-[10px] text-muted-foreground">
        <Sparkles className="h-3 w-3" />
        Verdicts are never communicated by colour alone — every result pairs an icon and a label.
      </p>
    </div>
  );
}
