import * as React from "react";
import { Crosshair, Grid2x2Check, Play, TriangleAlert } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { VerdictBadge } from "@/components/evidence/VerdictBadge";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { FileField, SettingSlider } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import { formatPercent } from "@/lib/utils";
import type { AnalysisResponse, BoundingBox } from "@/types";

export default function VisualGrounding() {
  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [query, setQuery] = React.useState("");
  const [boxThreshold, setBoxThreshold] = React.useState(0.3);
  const [textThreshold, setTextThreshold] = React.useState(0.25);
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<AnalysisResponse | null>(null);
  const [selectedId, setSelectedId] = React.useState<string | null>(null);

  React.useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleGround = async () => {
    if (!file && !previewUrl) return;
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      let fileId: string | undefined;
      if (file) {
        const uploaded = await api.uploadImage(file);
        fileId = uploaded.file_id;
      }
      const response = await runAnalysis(() =>
        api.grounding({
          query: query.trim(),
          file_id: fileId,
          box_threshold: boxThreshold,
          text_threshold: textThreshold,
        }),
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Grounding failed.");
    } finally {
      setRunning(false);
    }
  };

  const grounded = React.useMemo(
    () =>
      (result?.evidence ?? []).filter(
        (e) => e.bbox !== null && e.bbox !== undefined,
      ),
    [result],
  );

  const allBoxes: BoundingBox[] = React.useMemo(
    () => result?.boxes ?? grounded.map((e) => e.bbox as BoundingBox),
    [result, grounded],
  );

  const distractors = (result?.hallucination_categories ?? []).filter((c) =>
    c.includes("DISTRACTOR") || c.includes("FALSE_POSITIVE"),
  );

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Workspace"
        title="Visual Grounding"
        description="Open-vocabulary object grounding with detection scores, semantic similarity, distractor warnings and grounding reliability."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)_400px]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Crosshair className="h-3.5 w-3.5 text-accent" /> Grounding Input
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <FileField
              id="grounding-image"
              label="Image"
              accept="image/jpeg,image/png,image/webp"
              file={file}
              onFile={setFile}
              hint="Choose an image to ground against…"
            />

            <div className="space-y-1.5">
              <label htmlFor="grounding-query" className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Target object query
              </label>
              <Textarea
                id="grounding-query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. red umbrella"
                className="min-h-[56px]"
              />
            </div>

            <Separator />

            <div className="space-y-3">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Detection thresholds
              </p>
              <SettingSlider label="Box threshold" value={boxThreshold} onChange={setBoxThreshold} />
              <SettingSlider label="Text threshold" value={textThreshold} onChange={setTextThreshold} />
            </div>

            <Button
              className="w-full gap-2"
              onClick={() => void handleGround()}
              disabled={running || !query.trim() || (!file && !previewUrl)}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Ground Objects
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">Running grounding…</span>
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

        <Card>
          <CardHeader className="pb-3">
            <CardTitle>Grounding Overlay</CardTitle>
          </CardHeader>
          <CardContent>
            <ImageCanvas
              src={previewUrl}
              boxes={allBoxes}
              showMasks={false}
              selectedId={selectedId}
              emptyLabel="Upload an image and run grounding to render boxes"
            />
          </CardContent>
        </Card>

        <div className="min-w-0 space-y-3">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center gap-2">
                <Grid2x2Check className="h-3.5 w-3.5 text-accent" /> Grounded Objects
              </CardTitle>
            </CardHeader>
            <CardContent>
              {grounded.length === 0 ? (
                <EmptyState
                  title="No grounded objects"
                  description="Run grounding to surface candidate boxes, labels and scores."
                  compact
                />
              ) : (
                <ul className="space-y-1.5">
                  {grounded.map((record) => (
                    <li key={record.evidence_id}>
                      <button
                        type="button"
                        onClick={() =>
                          setSelectedId(selectedId === record.evidence_id ? null : record.evidence_id)
                        }
                        className="flex w-full items-center justify-between gap-2 rounded-md border border-border bg-surface-muted/30 px-3 py-2 text-left transition-colors hover:bg-surface-muted/60"
                      >
                        <span className="min-w-0">
                          <span className="block truncate text-xs text-foreground">
                            {record.label ?? record.type.replace(/_/g, " ")}
                          </span>
                          {record.description ? (
                            <span className="block truncate text-[11px] text-muted-foreground">
                              {record.description}
                            </span>
                          ) : null}
                        </span>
                        <span className="flex shrink-0 items-center gap-1.5">
                          {record.score !== null && record.score !== undefined ? (
                            <Badge variant="muted" className="font-mono text-[10px]">
                              {record.score.toFixed(2)}
                            </Badge>
                          ) : null}
                          {record.similarity !== null && record.similarity !== undefined ? (
                            <Badge variant="outline" className="text-[10px]">
                              sim {formatPercent(record.similarity, 0)}
                            </Badge>
                          ) : null}
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Grounding Reliability</CardTitle>
            </CardHeader>
            <CardContent className="space-y-2">
              {!result ? (
                <p className="text-xs text-muted-foreground">No grounding analysis has been run.</p>
              ) : result.claims.length === 0 ? (
                <div className="flex items-center gap-2">
                  <VerdictBadge verdict={result.overall_verdict ?? null} />
                  <span className="text-[11px] text-muted-foreground">No per-object reliability labels returned.</span>
                </div>
              ) : (
                <ul className="space-y-1.5">
                  {result.claims.map((claim) => (
                    <li key={claim.claim_id} className="flex items-center justify-between gap-2">
                      <span className="truncate text-xs text-foreground">{claim.text}</span>
                      <VerdictBadge verdict={claim.verdict} />
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>

          {distractors.length > 0 ? (
            <Card className="border-insufficient/40">
              <CardHeader className="pb-2">
                <CardTitle className="flex items-center gap-2">
                  <TriangleAlert className="h-3.5 w-3.5 text-insufficient" /> Distractor Warnings
                </CardTitle>
              </CardHeader>
              <CardContent className="flex flex-wrap gap-1.5">
                {distractors.map((category) => (
                  <Badge key={category} variant="insufficient">
                    {category.replace(/_/g, " ")}
                  </Badge>
                ))}
              </CardContent>
            </Card>
          ) : null}
        </div>
      </div>
    </div>
  );
}
