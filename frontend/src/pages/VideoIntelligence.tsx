import * as React from "react";
import { Clock, Film, Play, Upload, Video as VideoIcon } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Progress } from "@/components/ui/progress";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { VideoPlayer } from "@/components/media/VideoPlayer";
import { VideoThumbnails } from "@/components/media/VideoThumbnails";
import { AnalysisResultsPanel } from "@/components/evidence/AnalysisResultsPanel";
import { EmptyState } from "@/components/common/EmptyState";
import { useAnalysisJob } from "@/hooks/useAnalysisJob";
import { useAnalysisStore } from "@/store/analysisStore";
import { api } from "@/lib/api";
import { formatTimestamp } from "@/lib/utils";
import type { VerificationSettings } from "@/types";

export default function VideoIntelligence() {
  const media = useAnalysisStore((s) => s.media);
  const setMedia = useAnalysisStore((s) => s.setMedia);
  const result = useAnalysisStore((s) => s.result);
  const selectedClaimId = useAnalysisStore((s) => s.selectedClaimId);
  const selectClaim = useAnalysisStore((s) => s.selectClaim);
  const selectedEvidenceId = useAnalysisStore((s) => s.selectedEvidenceId);
  const selectEvidence = useAnalysisStore((s) => s.selectEvidence);

  const { stream, isRunning, begin, cancel } = useAnalysisJob();

  const [file, setFile] = React.useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null);
  const [question, setQuestion] = React.useState("");
  const [caption, setCaption] = React.useState("");
  const [frames, setFrames] = React.useState(16);
  const [adaptive, setAdaptive] = React.useState(true);
  const [seekTo, setSeekTo] = React.useState<number | null>(null);
  const [currentTime, setCurrentTime] = React.useState(0);
  const [settings] = React.useState<VerificationSettings>({
    verdict_threshold: 0.5,
    abstain_below_confidence: 0.45,
    require_evidence_for_support: true,
    use_calibrated_probabilities: true,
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
        const uploaded = await api.uploadVideo(file, signal);
        fileId = uploaded.file_id;
        setMedia({ fileId, name: file.name, mediaType: "video", url: previewUrl ?? uploaded.url });
      }
      return api.analyzeVideo(
        {
          file_id: fileId,
          question: question || undefined,
          caption: caption || undefined,
          frames,
          adaptive_sampling: adaptive,
          settings,
        },
        signal,
      );
    });
  };

  const temporalEvidence = (result?.evidence ?? []).filter(
    (e) => e.frame_timestamp !== null && e.frame_timestamp !== undefined,
  );

  return (
    <div className="grid gap-4 xl:grid-cols-[340px_minmax(0,1fr)_400px]">
      <Card className="h-fit">
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <VideoIcon className="h-3.5 w-3.5 text-accent" /> Video Input
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-1.5">
            <Label htmlFor="video-file">Video</Label>
            <label
              htmlFor="video-file"
              className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-dashed border-border bg-surface-muted/40 px-3 py-2.5 text-xs text-muted-foreground transition-colors hover:border-accent/50"
            >
              <span className="truncate">{file ? file.name : "Choose a video…"}</span>
              <Upload className="h-3.5 w-3.5" />
            </label>
            <input
              id="video-file"
              type="file"
              accept="video/mp4,video/avi,video/x-msvideo,video/webm"
              className="hidden"
              onChange={(e) => setFile(e.target.files?.[0] ?? null)}
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="video-question">Question</Label>
            <Textarea
              id="video-question"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="e.g. What happens after the person stands up?"
              className="min-h-[56px]"
            />
          </div>

          <div className="space-y-1.5">
            <Label htmlFor="video-caption">Caption / candidate description</Label>
            <Textarea
              id="video-caption"
              value={caption}
              onChange={(e) => setCaption(e.target.value)}
              placeholder="Optional model-generated description to verify"
              className="min-h-[56px]"
            />
          </div>

          <Separator />

          <div className="space-y-3">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Frame sampling
            </p>
            <div className="space-y-1.5">
              <div className="flex items-center justify-between text-[11px]">
                <span className="text-muted-foreground">Frames</span>
                <span className="font-mono text-foreground">{frames}</span>
              </div>
              <Slider value={frames} min={8} max={32} step={1} onValueChange={(v) => setFrames(Math.round(v))} />
            </div>
            <div className="flex items-center justify-between">
              <span className="text-xs text-muted-foreground">Adaptive sampling</span>
              <Switch checked={adaptive} onCheckedChange={setAdaptive} />
            </div>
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
            </div>
          ) : null}
        </CardContent>
      </Card>

      <div className="space-y-3">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="flex items-center gap-2">
              <Film className="h-3.5 w-3.5 text-accent" /> Player
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <VideoPlayer
              src={displaySrc}
              seekTo={seekTo}
              markers={temporalEvidence.map((e) => ({
                at: e.frame_timestamp as number,
                label: e.label ?? e.type,
              }))}
              onTimeUpdate={setCurrentTime}
              emptyLabel="Upload a video to begin verification"
            />
            <VideoThumbnails
              src={displaySrc}
              count={Math.min(12, frames)}
              activeTime={currentTime}
              onSelect={setSeekTo}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
            <CardTitle className="flex items-center gap-2">
              <Clock className="h-3.5 w-3.5 text-accent" /> Temporal Evidence
            </CardTitle>
            <div className="flex items-center gap-1.5 text-[10px] text-muted-foreground">
              <Badge variant="supported" className="text-[10px]">
                verified
              </Badge>
              <Badge variant="insufficient" className="text-[10px]">
                estimated
              </Badge>
            </div>
          </CardHeader>
          <CardContent>
            {temporalEvidence.length === 0 ? (
              <EmptyState
                title="No timestamped evidence"
                description="Run a video analysis to surface timestamp-linked evidence."
                compact
              />
            ) : (
              <ul className="space-y-1.5">
                {temporalEvidence.map((record) => (
                  <li key={record.evidence_id}>
                    <button
                      type="button"
                      onClick={() => {
                        selectEvidence(record.evidence_id);
                        setSeekTo(record.frame_timestamp as number);
                      }}
                      className="flex w-full items-center justify-between gap-3 rounded-md border border-border bg-surface-muted/30 px-3 py-2 text-left transition-colors hover:bg-surface-muted/60"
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
                        <span className="font-mono text-[11px] text-muted-foreground">
                          {formatTimestamp(record.frame_timestamp)}
                        </span>
                        <Badge
                          variant={record.timestamp_verified ? "supported" : "insufficient"}
                          className="text-[10px]"
                        >
                          {record.timestamp_verified ? "verified" : "estimated"}
                        </Badge>
                      </span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardContent className="p-3 text-[11px] leading-relaxed text-muted-foreground">
            Clicking a temporal evidence item seeks the player to its timestamp. Evidence marked{" "}
            <span className="text-foreground">estimated</span> was inferred from sampled frames and
            has not been validated against the full timeline.
          </CardContent>
        </Card>
      </div>

      <div className="min-w-0">
        <AnalysisResultsPanel
          result={result}
          selectedClaimId={selectedClaimId}
          onSelectClaim={(id) => selectClaim(id === selectedClaimId ? null : id)}
          selectedEvidenceId={selectedEvidenceId}
          onSelectEvidence={selectEvidence}
          onSeek={setSeekTo}
        />
      </div>
    </div>
  );
}
