import * as React from "react";
import { Crosshair, Eye, Layers, Play, ScanLine, Upload } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { AnalysisResultsPanel } from "@/components/evidence/AnalysisResultsPanel";
import { useAnalysisJob } from "@/hooks/useAnalysisJob";
import { useAnalysisStore, claimVisualEvidence } from "@/store/analysisStore";
import { api } from "@/lib/api";
import { cn } from "@/lib/utils";
import type { VerificationSettings } from "@/types";

export default function ImageIntelligence() {
  const media = useAnalysisStore((s) => s.media);
  const setMedia = useAnalysisStore((s) => s.setMedia);
  const result = useAnalysisStore((s) => s.result);
  const selectedClaimId = useAnalysisStore((s) => s.selectedClaimId);
  const selectClaim = useAnalysisStore((s) => s.selectClaim);
  const selectedEvidenceId = useAnalysisStore((s) => s.selectedEvidenceId);
  const selectEvidence = useAnalysisStore((s) => s.selectEvidence);
  const layers = useAnalysisStore((s) => s.layers);
  const setLayer = useAnalysisStore((s) => s.setLayer);

  const { stream, isRunning, begin, cancel } = useAnalysisJob();

  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [question, setQuestion] = React.useState("");
  const [candidate, setCandidate] = React.useState("");
  const [claim, setClaim] = React.useState("");
  const [settings, setSettings] = React.useState<VerificationSettings>({
    verdict_threshold: 0.5,
    abstain_below_confidence: 0.45,
    require_evidence_for_support: true,
    use_calibrated_probabilities: true,
    enable_proactive_mode: true,
  });

  React.useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const displaySrc = previewUrl ?? media?.url ?? null;

  const handleAnalyze = () => {
    if (!file && !media?.fileId) return;
    void begin(async (signal) => {
      let fileId = media?.fileId;
      if (file) {
        const uploaded = await api.uploadImage(file, signal);
        fileId = uploaded.file_id;
        setMedia({ fileId, name: file.name, mediaType: "image", url: previewUrl ?? uploaded.url });
      }
      return api.analyzeImage(
        {
          file_id: fileId,
          question: question || undefined,
          candidate_answer: candidate || undefined,
          claim: claim || undefined,
          settings,
        },
        signal,
      );
    });
  };

  const allBoxes = React.useMemo(
    () =>
      result?.boxes ??
      (result?.evidence ?? []).map((e) => e.bbox).filter((b): b is NonNullable<typeof b> => Boolean(b)),
    [result],
  );
  const allMasks = React.useMemo(
    () =>
      result?.masks ??
      (result?.evidence ?? []).map((e) => e.mask).filter((m): m is NonNullable<typeof m> => Boolean(m)),
    [result],
  );

  const highlighted = React.useMemo(
    () => (selectedClaimId ? claimVisualEvidence(result, selectedClaimId) : { boxes: [], masks: [] }),
    [result, selectedClaimId],
  );

  const activeBoxes = selectedClaimId ? highlighted.boxes : allBoxes;
  const activeMasks = selectedClaimId ? highlighted.masks : allMasks;

  return (
    <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)_400px]">
      {/* Left panel */}
      <Card className="h-fit">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <ScanLine className="h-3.5 w-3.5 text-accent" /> Verification Input
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor="image-file">Image</Label>
            <label
              htmlFor="image-file"
              className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-dashed border-border bg-surface-muted/40 px-3 py-2.5 text-xs text-muted-foreground transition-colors hover:border-accent/50"
            >
              <span className="truncate">{file ? file.name : "Choose an image…"}</span>
              <Upload className="h-3.5 w-3.5" />
            </label>
            <input
              id="image-file"
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="question">Question</Label>
            <Textarea
              id="question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. How many dogs are in the image?"
              className="min-h-[56px]"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="candidate">Candidate answer</Label>
            <Input
              id="candidate"
              value={candidate}
              onChange={(e) => setCandidate(e.target.value)}
              placeholder="Model-generated answer to verify"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="claim">Claim</Label>
            <Textarea
              id="claim"
              value={claim}
              onChange={(e) => setClaim(e.target.value)}
              placeholder="Optional: a specific claim to verify"
              className="min-h-[48px]"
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
            <SettingSwitch
              label="Enable proactive mode"
              checked={settings.enable_proactive_mode ?? true}
              onChange={(v) => setSettings((s) => ({ ...s, enable_proactive_mode: v }))}
            />
          </div>

          <div className="flex gap-2">
            <Button
              className="flex-1 gap-2"
              onClick={handleAnalyze}
              disabled={isRunning || (!file && !media?.fileId)}
              loading={isRunning}
            >
              <Play className="h-3.5 w-3.5" /> Analyze
            </Button>
            {isRunning ? (
              <Button variant="outline" onClick={() => void cancel()}>
                Cancel
              </Button>
            ) : null}
          </div>

          {(isRunning || stream.message) && stream.status !== "idle" ? (
            <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-muted-foreground">{stream.stage ?? "Processing"}</span>
                <span className="font-mono text-muted-foreground">{Math.round(stream.progress)}%</span>
              </div>
              <Progress value={stream.progress / 100} indeterminate={stream.progress === 0 && isRunning} />
              {stream.message ? (
                <p className="text-[11px] text-muted-foreground">{stream.message}</p>
              ) : null}
            </div>
          ) : null}

          {stream.error ? (
            <div className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2.5">
              <p className="text-xs text-contradicted">{stream.error}</p>
              {stream.error.includes("reach") || stream.error.includes("not") ? (
                <p className="mt-1 text-[11px] text-muted-foreground">
                  Ensure the backend is running and the model artifacts are available.
                </p>
              ) : null}
            </div>
          ) : null}
        </CardContent>
      </Card>

      {/* Center panel */}
      <div className="space-y-3">
        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
            <CardTitle className="flex items-center gap-2">
              <Eye className="h-3.5 w-3.5 text-accent" /> Visual Evidence
            </CardTitle>
            <div className="flex items-center gap-2">
              <LayerToggle
                active={layers.showBoxes}
                onClick={() => setLayer("showBoxes", !layers.showBoxes)}
                icon={<Crosshair className="h-3.5 w-3.5" />}
                label="Boxes"
              />
              <LayerToggle
                active={layers.showMasks}
                onClick={() => setLayer("showMasks", !layers.showMasks)}
                icon={<Layers className="h-3.5 w-3.5" />}
                label="Masks"
              />
              <LayerToggle
                active={layers.showLabels}
                onClick={() => setLayer("showLabels", !layers.showLabels)}
                icon={<Eye className="h-3.5 w-3.5" />}
                label="Labels"
              />
            </div>
          </CardHeader>
          <CardContent>
            <ImageCanvas
              src={displaySrc}
              boxes={activeBoxes}
              masks={activeMasks}
              showBoxes={layers.showBoxes}
              showMasks={layers.showMasks}
              showLabels={layers.showLabels}
              maskOpacity={layers.maskOpacity}
              onMaskOpacityChange={(v) => setLayer("maskOpacity", v)}
              selectedId={selectedEvidenceId}
              onSelectBox={() => undefined}
              emptyLabel="Upload an image to begin verification"
            />
            {selectedClaimId ? (
              <div className="mt-2 flex items-center gap-2">
                <Badge variant="accent">Showing evidence for selected claim</Badge>
                <button
                  type="button"
                  className="text-[11px] text-muted-foreground underline-offset-2 hover:underline"
                  onClick={() => selectClaim(null)}
                >
                  clear selection
                </button>
              </div>
            ) : null}
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-3">
            <p className="text-[11px] leading-relaxed text-muted-foreground">
              Selecting a claim in the results panel highlights its associated bounding boxes and
              masks. Overlays are only rendered for evidence the backend actually returned.
            </p>
          </CardContent>
        </Card>
      </div>

      {/* Right panel */}
      <div className="min-w-0">
        <AnalysisResultsPanel
          result={result}
          selectedClaimId={selectedClaimId}
          onSelectClaim={(id) => selectClaim(id === selectedClaimId ? null : id)}
          selectedEvidenceId={selectedEvidenceId}
          onSelectEvidence={selectEvidence}
        />
      </div>
    </div>
  );
}

/* ---- Small local controls ------------------------------------------------ */

function SettingSlider({
  label,
  value,
  onChange,
}: {
  label: string;
  value: number;
  onChange: (value: number) => void;
}) {
  return (
    <div className="space-y-1.5">
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono text-foreground">{value.toFixed(2)}</span>
      </div>
      <Slider value={value} min={0} max={1} step={0.05} onValueChange={onChange} />
    </div>
  );
}

function SettingSwitch({
  label,
  checked,
  onChange,
}: {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-xs text-muted-foreground">{label}</span>
      <Switch checked={checked} onCheckedChange={onChange} />
    </div>
  );
}

function LayerToggle({
  active,
  onClick,
  icon,
  label,
}: {
  active: boolean;
  onClick: () => void;
  icon: React.ReactNode;
  label: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      className={cn(
        "flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] transition-colors",
        active
          ? "border-accent/50 bg-accent/10 text-foreground"
          : "border-border text-muted-foreground hover:text-foreground",
      )}
    >
      {icon}
      {label}
    </button>
  );
}
