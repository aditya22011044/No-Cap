import * as React from "react";
import { Layers, Play } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { FileField, SettingSlider } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import { formatPercent } from "@/lib/utils";
import type { AnalysisResponse, MaskOverlay } from "@/types";

export default function SegmentationIntelligence() {
  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [query, setQuery] = React.useState("");
  const [maxMasks, setMaxMasks] = React.useState(20);
  const [minArea, setMinArea] = React.useState(0.0005);
  const [showMasks, setShowMasks] = React.useState(true);
  const [maskOpacity, setMaskOpacity] = React.useState(0.45);
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<AnalysisResponse | null>(null);

  React.useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const handleSegment = async () => {
    if (!file && !previewUrl) return;
    setRunning(true);
    setError(null);
    try {
      let fileId: string | undefined;
      if (file) {
        const uploaded = await api.uploadImage(file);
        fileId = uploaded.file_id;
      }
      const response = await runAnalysis(() =>
        api.segmentation({
          query: query.trim() || undefined,
          file_id: fileId,
          max_masks: Math.round(maxMasks),
          min_mask_area_ratio: minArea,
        }),
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Segmentation failed.");
    } finally {
      setRunning(false);
    }
  };

  const masks: MaskOverlay[] = React.useMemo(
    () =>
      result?.masks ??
      (result?.evidence ?? []).map((e) => e.mask).filter((m): m is MaskOverlay => Boolean(m)),
    [result],
  );

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Workspace"
        title="Segmentation Intelligence"
        description="Mask generation with quality control, area ratios and grounding reliability. Masks are only shown when the segmentation model is available."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)_400px]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Layers className="h-3.5 w-3.5 text-accent" /> Segmentation Input
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <FileField
              id="segmentation-image"
              label="Image"
              accept="image/jpeg,image/png,image/webp"
              file={file}
              onFile={setFile}
              hint="Choose an image to segment…"
            />

            <div className="space-y-1.5">
              <label htmlFor="segmentation-query" className="text-[11px] font-medium uppercase tracking-wider text-muted-foreground">
                Query (optional)
              </label>
              <Textarea
                id="segmentation-query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. person, dog, bicycle — leave blank for automatic masks"
                className="min-h-[56px]"
              />
            </div>

            <Separator />

            <div className="space-y-3">
              <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                Mask parameters
              </p>
              <SettingSlider
                label="Max masks"
                value={maxMasks}
                min={1}
                max={20}
                step={1}
                digits={0}
                onChange={(v) => setMaxMasks(v)}
              />
              <SettingSlider
                label="Min area ratio"
                value={minArea}
                min={0}
                max={0.01}
                step={0.0005}
                digits={4}
                onChange={setMinArea}
              />
              <div className="flex items-center justify-between">
                <span className="text-xs text-muted-foreground">Show masks</span>
                <Switch checked={showMasks} onCheckedChange={setShowMasks} />
              </div>
            </div>

            <Button
              className="w-full gap-2"
              onClick={() => void handleSegment()}
              disabled={running || (!file && !previewUrl)}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Generate Masks
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">Generating masks…</span>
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
            <CardTitle>Mask Overlay</CardTitle>
          </CardHeader>
          <CardContent>
            <ImageCanvas
              src={previewUrl}
              boxes={result?.boxes ?? []}
              masks={masks}
              showMasks={showMasks}
              showLabels={false}
              maskOpacity={maskOpacity}
              onMaskOpacityChange={setMaskOpacity}
              emptyLabel="Upload an image and run segmentation to render masks"
            />
          </CardContent>
        </Card>

        <div className="min-w-0 space-y-3">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Generated Masks</CardTitle>
            </CardHeader>
            <CardContent>
              {masks.length === 0 ? (
                <EmptyState
                  title="No masks generated"
                  description="Run segmentation to surface masks with their area ratios and scores."
                  compact
                />
              ) : (
                <ul className="space-y-1.5">
                  {masks.map((mask) => (
                    <li
                      key={mask.mask_id}
                      className="flex items-center justify-between gap-2 rounded-md border border-border bg-surface-muted/30 px-3 py-2"
                    >
                      <span className="min-w-0 truncate text-xs text-foreground">
                        {mask.label ?? mask.mask_id}
                      </span>
                      <span className="flex shrink-0 items-center gap-1.5">
                        {mask.area_ratio !== null && mask.area_ratio !== undefined ? (
                          <Badge variant="outline" className="text-[10px]">
                            area {formatPercent(mask.area_ratio, 1)}
                          </Badge>
                        ) : null}
                        {mask.score !== null && mask.score !== undefined ? (
                          <Badge variant="muted" className="font-mono text-[10px]">
                            {mask.score.toFixed(2)}
                          </Badge>
                        ) : null}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader className="pb-2">
              <CardTitle>Segmentation Hallucinations</CardTitle>
            </CardHeader>
            <CardContent>
              {(result?.hallucination_categories ?? []).length === 0 ? (
                <p className="text-xs text-muted-foreground">
                  No segmentation hallucination categories were flagged.
                </p>
              ) : (
                <div className="flex flex-wrap gap-1.5">
                  {(result?.hallucination_categories ?? []).map((category) => (
                    <Badge key={category} variant="contradicted">
                      {category.replace(/_/g, " ")}
                    </Badge>
                  ))}
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardContent className="p-3 text-[11px] leading-relaxed text-muted-foreground">
              Masks that do not correspond to a real object are flagged as segmentation
              hallucinations. When the segmentation model is unavailable the backend returns no masks
              and this panel stays empty.
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
