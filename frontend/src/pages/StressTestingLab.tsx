import * as React from "react";
import { Activity, Play } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { Select } from "@/components/ui/select";
import { VerdictBadge } from "@/components/evidence/VerdictBadge";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { PageHeader } from "@/components/common/PageHeader";
import { FileField, SettingSlider } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import { formatPercent, humanizeEnum } from "@/lib/utils";
import type { AnalysisResponse, Verdict } from "@/types";

type TransformType = "brightness" | "contrast" | "blur" | "noise" | "grayscale" | "jpeg";

const TRANSFORMS: Array<{ value: TransformType; label: string }> = [
  { value: "brightness", label: "Brightness" },
  { value: "contrast", label: "Contrast" },
  { value: "blur", label: "Gaussian Blur" },
  { value: "noise", label: "Gaussian Noise" },
  { value: "grayscale", label: "Grayscale" },
  { value: "jpeg", label: "JPEG Compression" },
];

function loadImage(file: File): Promise<{ image: HTMLImageElement; revoke: () => void }> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    image.onload = () => resolve({ image, revoke: () => URL.revokeObjectURL(url) });
    image.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error("Unable to decode the image for transformation."));
    };
    image.src = url;
  });
}

/** Applies a deterministic, browser-side perturbation at the given severity. */
async function transformImage(file: File, transform: TransformType, severity: number): Promise<File> {
  const { image, revoke } = await loadImage(file);
  const canvas = document.createElement("canvas");
  const scale = Math.min(1, 1024 / Math.max(image.width, image.height));
  canvas.width = Math.max(1, Math.round(image.width * scale));
  canvas.height = Math.max(1, Math.round(image.height * scale));
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    revoke();
    return file;
  }

  if (transform === "brightness") ctx.filter = `brightness(${1 + severity})`;
  else if (transform === "contrast") ctx.filter = `contrast(${1 + severity * 1.5})`;
  else if (transform === "blur") ctx.filter = `blur(${severity * 10}px)`;
  else if (transform === "grayscale") ctx.filter = `grayscale(${severity})`;

  ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
  revoke();

  if (transform === "noise") {
    const data = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const magnitude = severity * 90;
    for (let i = 0; i < data.data.length; i += 4) {
      const noise = (Math.random() - 0.5) * magnitude;
      data.data[i] = Math.max(0, Math.min(255, data.data[i] + noise));
      data.data[i + 1] = Math.max(0, Math.min(255, data.data[i + 1] + noise));
      data.data[i + 2] = Math.max(0, Math.min(255, data.data[i + 2] + noise));
    }
    ctx.putImageData(data, 0, 0);
  }

  const quality = transform === "jpeg" ? Math.max(0.1, 1 - severity) : 0.92;
  const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, "image/jpeg", quality));
  if (!blob) return file;
  return new File([blob], `transformed-${transform}.jpg`, { type: "image/jpeg" });
}

export default function StressTestingLab() {
  const [file, setFile] = React.useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = React.useState<string | null>(null);
  const [transformedUrl, setTransformedUrl] = React.useState<string | null>(null);
  const [question, setQuestion] = React.useState("");
  const [transform, setTransform] = React.useState<TransformType>("blur");
  const [severity, setSeverity] = React.useState(0.4);
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [originalResult, setOriginalResult] = React.useState<AnalysisResponse | null>(null);
  const [transformedResult, setTransformedResult] = React.useState<AnalysisResponse | null>(null);

  React.useEffect(() => {
    if (!file) {
      setOriginalUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setOriginalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  React.useEffect(() => {
    if (!file) {
      setTransformedUrl(null);
      return;
    }
    let revoke: string | null = null;
    void transformImage(file, transform, severity).then((out) => {
      revoke = URL.createObjectURL(out);
      setTransformedUrl(revoke);
    });
    return () => {
      if (revoke) URL.revokeObjectURL(revoke);
    };
  }, [file, transform, severity]);

  const handleRun = async () => {
    if (!file) return;
    setRunning(true);
    setError(null);
    try {
      const originalId = (await api.uploadImage(file)).file_id;
      const transformed = await transformImage(file, transform, severity);
      const transformedId = (await api.uploadImage(transformed)).file_id;
      const payload = { question: question.trim() || undefined };
      const base = await runAnalysis(() => api.analyzeImage({ file_id: originalId, ...payload }));
      const pert = await runAnalysis(() => api.analyzeImage({ file_id: transformedId, ...payload }));
      setOriginalResult(base);
      setTransformedResult(pert);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Stress test failed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Lab"
        title="Stress Testing Lab"
        description="Apply a controlled perturbation at a chosen severity and compare the original and transformed predictions. Transformations are applied locally in the browser."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Activity className="h-3.5 w-3.5 text-accent" /> Perturbation
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <FileField
              id="stress-image"
              label="Image"
              accept="image/jpeg,image/png,image/webp"
              file={file}
              onFile={setFile}
              hint="Choose an image…"
            />

            <div className="space-y-1.5">
              <label htmlFor="stress-question" className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Question / claim
              </label>
              <Textarea
                id="stress-question"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="e.g. What is the person holding?"
                className="min-h-[56px]"
              />
            </div>

            <Separator />

            <div className="space-y-1.5">
              <label htmlFor="stress-transform" className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Transformation
              </label>
              <Select
                id="stress-transform"
                value={transform}
                onChange={(e) => setTransform(e.target.value as TransformType)}
                options={TRANSFORMS}
              />
            </div>

            <SettingSlider label="Severity" value={severity} onChange={setSeverity} />

            <Button
              className="w-full gap-2"
              onClick={() => void handleRun()}
              disabled={running || !file}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Run Stress Test
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">
                  Analysing original and transformed inputs…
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
          <div className="grid gap-3 md:grid-cols-2">
            <Card>
              <CardHeader className="pb-3">
                <CardTitle>Original</CardTitle>
              </CardHeader>
              <CardContent>
                <ImageCanvas src={originalUrl} emptyLabel="Upload an image" />
              </CardContent>
            </Card>
            <Card>
              <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
                <CardTitle>Transformed</CardTitle>
                <Badge variant="outline">
                  {humanizeEnum(transform)} · {Math.round(severity * 100)}%
                </Badge>
              </CardHeader>
              <CardContent>
                <ImageCanvas src={transformedUrl} emptyLabel="Transformation preview" />
              </CardContent>
            </Card>
          </div>

          <div className="grid gap-3 md:grid-cols-2">
            <ResultSummary title="Original Prediction" result={originalResult} />
            <ResultSummary title="Transformed Prediction" result={transformedResult} />
          </div>
        </div>
      </div>
    </div>
  );
}

function ResultSummary({ title, result }: { title: string; result: AnalysisResponse | null }) {
  const counts = React.useMemo(() => {
    const tally: Record<Verdict, number> = { SUPPORTED: 0, CONTRADICTED: 0, INSUFFICIENT_EVIDENCE: 0 };
    for (const claim of result?.claims ?? []) if (claim.verdict) tally[claim.verdict] += 1;
    return tally;
  }, [result]);

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle>{title}</CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        {!result ? (
          <p className="text-xs text-muted-foreground">Not yet evaluated.</p>
        ) : (
          <>
            <VerdictBadge verdict={result.overall_verdict ?? null} />
            <div className="flex flex-wrap gap-1.5">
              <Badge variant="supported">supported {counts.SUPPORTED}</Badge>
              <Badge variant="contradicted">contradicted {counts.CONTRADICTED}</Badge>
              <Badge variant="insufficient">insufficient {counts.INSUFFICIENT_EVIDENCE}</Badge>
            </div>
            <Separator />
            <div className="space-y-1">
              {result.claims.map((claim, i) => (
                <div key={claim.claim_id} className="flex items-center justify-between gap-2 text-[11px]">
                  <span className="min-w-0 truncate text-muted-foreground">
                    C{String(i + 1).padStart(2, "0")} · {claim.text}
                  </span>
                  <span className="shrink-0 font-mono text-muted-foreground">
                    {formatPercent(claim.calibrated_confidence ?? claim.confidence)}
                  </span>
                </div>
              ))}
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
