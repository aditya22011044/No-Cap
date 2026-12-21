import * as React from "react";
import { GitCompare, Play } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { AnalysisResultsPanel } from "@/components/evidence/AnalysisResultsPanel";
import { PageHeader } from "@/components/common/PageHeader";
import { FileField } from "@/components/common/FormControls";
import { api } from "@/lib/api";
import { runAnalysis } from "@/lib/analysis";
import type { AnalysisResponse } from "@/types";

export default function CounterfactualLab() {
  const [originalFile, setOriginalFile] = React.useState<File | null>(null);
  const [counterFile, setCounterFile] = React.useState<File | null>(null);
  const [originalUrl, setOriginalUrl] = React.useState<string | null>(null);
  const [counterUrl, setCounterUrl] = React.useState<string | null>(null);
  const [query, setQuery] = React.useState("");
  const [originalCategory, setOriginalCategory] = React.useState("");
  const [replacementCategory, setReplacementCategory] = React.useState("");
  const [running, setRunning] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [result, setResult] = React.useState<AnalysisResponse | null>(null);

  React.useEffect(() => {
    if (!originalFile) {
      setOriginalUrl(null);
      return;
    }
    const url = URL.createObjectURL(originalFile);
    setOriginalUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [originalFile]);

  React.useEffect(() => {
    if (!counterFile) {
      setCounterUrl(null);
      return;
    }
    const url = URL.createObjectURL(counterFile);
    setCounterUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [counterFile]);

  const handleCompare = async () => {
    if (!query.trim()) return;
    setRunning(true);
    setError(null);
    try {
      let originalId: string | undefined;
      let counterId: string | undefined;
      if (originalFile) originalId = (await api.uploadImage(originalFile)).file_id;
      if (counterFile) counterId = (await api.uploadImage(counterFile)).file_id;
      const response = await runAnalysis(() =>
        api.counterfactual({
          query: query.trim(),
          original_file_id: originalId,
          counterfactual_file_id: counterId,
          original_category: originalCategory.trim() || undefined,
          replacement_category: replacementCategory.trim() || undefined,
        }),
      );
      setResult(response);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Counterfactual analysis failed.");
    } finally {
      setRunning(false);
    }
  };

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Workspace"
        title="Counterfactual Lab"
        description="Compare grounding on an original image against a counterfactual with an object substituted or removed. Surfaces object-absence accuracy, distractor rejection and counterfactual consistency."
      />

      <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)_400px]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <GitCompare className="h-3.5 w-3.5 text-accent" /> Pair Input
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor="cf-query">Target query</Label>
              <Input
                id="cf-query"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="e.g. traffic light"
              />
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="space-y-1.5">
                <Label htmlFor="cf-original-cat">Original category</Label>
                <Input
                  id="cf-original-cat"
                  value={originalCategory}
                  onChange={(e) => setOriginalCategory(e.target.value)}
                  placeholder="e.g. truck"
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="cf-replace-cat">Replacement category</Label>
                <Input
                  id="cf-replace-cat"
                  value={replacementCategory}
                  onChange={(e) => setReplacementCategory(e.target.value)}
                  placeholder="e.g. car"
                />
              </div>
            </div>

            <Separator />

            <FileField
              id="cf-original"
              label="Original image"
              accept="image/jpeg,image/png,image/webp"
              file={originalFile}
              onFile={setOriginalFile}
              hint="Original image…"
            />
            <FileField
              id="cf-counter"
              label="Counterfactual image"
              accept="image/jpeg,image/png,image/webp"
              file={counterFile}
              onFile={setCounterFile}
              hint="Counterfactual image…"
            />

            <Button
              className="w-full gap-2"
              onClick={() => void handleCompare()}
              disabled={running || !query.trim()}
              loading={running}
            >
              <Play className="h-3.5 w-3.5" /> Compare Pair
            </Button>

            {running ? (
              <div className="space-y-1.5 rounded-md border border-border bg-surface-muted/30 p-2.5">
                <span className="text-[11px] text-muted-foreground">Comparing counterfactual pair…</span>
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

        <div className="grid gap-3 md:grid-cols-2">
          <Card>
            <CardHeader className="pb-3">
              <CardTitle>Original</CardTitle>
            </CardHeader>
            <CardContent>
              <ImageCanvas
                src={originalUrl}
                boxes={result?.boxes ?? []}
                emptyLabel="Upload the original image"
              />
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="pb-3">
              <CardTitle>Counterfactual</CardTitle>
            </CardHeader>
            <CardContent>
              <ImageCanvas
                src={counterUrl}
                boxes={result?.boxes ?? []}
                emptyLabel="Upload the counterfactual image"
              />
            </CardContent>
          </Card>
        </div>

        <div className="min-w-0">
          <AnalysisResultsPanel result={result} />
        </div>
      </div>
    </div>
  );
}
