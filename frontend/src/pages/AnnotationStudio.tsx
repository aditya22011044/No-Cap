import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Check, Clock, ImageOff, Pencil, Plus, Send, Trash2 } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Textarea } from "@/components/ui/textarea";
import { Badge } from "@/components/ui/badge";
import { Select } from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { Separator } from "@/components/ui/separator";
import { ScrollArea } from "@/components/ui/scroll-area";
import { VerdictBadge } from "@/components/evidence/VerdictBadge";
import { ImageCanvas } from "@/components/media/ImageCanvas";
import { VideoPlayer } from "@/components/media/VideoPlayer";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { api } from "@/lib/api";
import { useSettingsStore } from "@/store/settingsStore";
import { formatPercent, formatTimestamp, humanizeEnum } from "@/lib/utils";
import { VERDICTS } from "@/types";
import type { AnnotationItem, AnnotationTask, TemporalSegment, Verdict } from "@/types";

const TASKS: AnnotationTask[] = [
  "claim_verification",
  "label_correction",
  "grounding_validation",
  "segmentation_validation",
  "temporal_annotation",
  "counterfactual_review",
  "ambiguous",
];

export default function AnnotationStudio() {
  const [task, setTask] = React.useState<AnnotationTask | "all">("all");
  const [selectedId, setSelectedId] = React.useState<string | null>(null);

  const queue = useQuery({
    queryKey: ["annotation", "queue", task],
    queryFn: async ({ signal }) =>
      api.annotationQueue(task === "all" ? undefined : task, signal),
    staleTime: 30_000,
  });

  const items = queue.data?.items ?? [];
  const active = items.find((item) => item.item_id === selectedId) ?? null;

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Data"
        title="Annotation Studio"
        description="Human review, label correction, grounding / segmentation validation and temporal annotation. Annotations are saved separately from the source datasets — models are never retrained automatically."
      />

      <div className="grid gap-4 xl:grid-cols-[320px_minmax(0,1fr)]">
        <Card className="h-fit">
          <CardHeader className="flex-row items-center justify-between space-y-0">
            <CardTitle className="flex items-center gap-2">
              <Pencil className="h-3.5 w-3.5 text-accent" /> Queue
            </CardTitle>
            <Select
              value={task}
              onChange={(e) => {
                setTask(e.target.value as AnnotationTask | "all");
                setSelectedId(null);
              }}
              options={[
                { value: "all", label: "All tasks" },
                ...TASKS.map((t) => ({ value: t, label: humanizeEnum(t) })),
              ]}
              className="h-7 w-auto text-xs"
            />
          </CardHeader>
          <CardContent>
            <QueryState
              isLoading={queue.isLoading}
              isError={queue.isError}
              error={queue.error}
              onRetry={() => void queue.refetch()}
              isEmpty={!queue.isLoading && items.length === 0}
              emptyTitle="No items in queue"
              emptyDescription="There are no annotation items for the selected task type."
              skeletonRows={4}
            >
              <ScrollArea className="max-h-[64vh] pr-1">
                <ul className="space-y-1.5">
                  {items.map((item) => {
                    const isActive = item.item_id === selectedId;
                    return (
                      <li key={item.item_id}>
                        <button
                          type="button"
                          onClick={() => setSelectedId(item.item_id)}
                          className={`flex w-full flex-col gap-1 rounded-md border px-3 py-2 text-left transition-colors ${
                            isActive
                              ? "border-accent/60 bg-accent/5"
                              : "border-border bg-surface-muted/30 hover:bg-surface-muted/60"
                          }`}
                        >
                          <span className="truncate text-xs text-foreground">
                            {item.claim_text ?? item.question ?? item.item_id}
                          </span>
                          <span className="flex items-center justify-between gap-2">
                            <Badge variant="outline" className="text-[10px]">
                              {humanizeEnum(item.task_type)}
                            </Badge>
                            {item.priority !== null && item.priority !== undefined ? (
                              <Badge variant="muted" className="text-[10px]">
                                P{item.priority}
                              </Badge>
                            ) : null}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </ScrollArea>
            </QueryState>
          </CardContent>
        </Card>

        <div className="min-w-0">
          {!active ? (
            <Card>
              <CardContent className="p-6">
                <EmptyState
                  icon={Pencil}
                  title="Select an item"
                  description="Choose an item from the queue to review its media, model prediction and candidate label."
                />
              </CardContent>
            </Card>
          ) : (
            <ReviewPanel
              key={active.item_id}
              item={active}
              onReviewed={() => {
                const index = items.findIndex((i) => i.item_id === active.item_id);
                const next = items[index + 1];
                setSelectedId(next ? next.item_id : null);
                void queue.refetch();
              }}
            />
          )}
        </div>
      </div>
    </div>
  );
}

function ReviewPanel({ item, onReviewed }: { item: AnnotationItem; onReviewed: () => void }) {
  const requireNotes = useSettingsStore((s) => s.settings.annotation_preferences?.require_notes ?? false);
  const autoAdvance = useSettingsStore((s) => s.settings.annotation_preferences?.auto_advance ?? true);

  const [verdict, setVerdict] = React.useState<Verdict | "">(item.candidate_verdict ?? "");
  const [accepted, setAccepted] = React.useState(true);
  const [correctedLabel, setCorrectedLabel] = React.useState(item.reference_labels?.[0] ?? "");
  const [notes, setNotes] = React.useState("");
  const [reviewer, setReviewer] = React.useState("reviewer");

  const [submitting, setSubmitting] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [done, setDone] = React.useState(false);

  const isTemporal = item.task_type === "temporal_annotation";

  const submitReview = async () => {
    setSubmitting(true);
    setError(null);
    try {
      await api.submitReview({
        item_id: item.item_id,
        task_type: item.task_type,
        verdict: verdict || null,
        corrected_label: correctedLabel.trim() || null,
        accepted,
        notes: notes.trim() || null,
        reviewed_by: reviewer.trim() || null,
      });
      setDone(true);
      if (autoAdvance) onReviewed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save review.");
    } finally {
      setSubmitting(false);
    }
  };

  const submitTemporal = async (segments: TemporalSegment[]) => {
    setSubmitting(true);
    setError(null);
    try {
      await api.submitTemporal({
        item_id: item.item_id,
        segments,
        verified: true,
        notes: notes.trim() || null,
        reviewed_by: reviewer.trim() || null,
      });
      setDone(true);
      if (autoAdvance) onReviewed();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save temporal annotation.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
          <CardTitle className="flex items-center gap-2">
            <Pencil className="h-3.5 w-3.5 text-accent" /> {humanizeEnum(item.task_type)}
          </CardTitle>
          <div className="flex items-center gap-1.5">
            <span className="font-mono text-[10px] text-muted-foreground">{item.item_id}</span>
            {item.status ? (
              <Badge variant="outline" className="text-[10px]">
                {item.status}
              </Badge>
            ) : null}
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {item.question ? <ReadOnly label="Question" value={item.question} /> : null}
          {item.claim_text ? <ReadOnly label="Claim" value={item.claim_text} /> : null}
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] text-muted-foreground">Model verdict</span>
            <VerdictBadge verdict={item.model_verdict} />
            {item.model_confidence !== null && item.model_confidence !== undefined ? (
              <Badge variant="muted" className="font-mono text-[10px]">
                {formatPercent(item.model_confidence)}
              </Badge>
            ) : null}
          </div>
        </CardContent>
      </Card>

      {isTemporal ? (
        <TemporalReview
          item={item}
          submitting={submitting}
          onSubmit={(segments) => void submitTemporal(segments)}
        />
      ) : (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle>Media & Prediction</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {item.pair ? (
              <div className="grid gap-3 md:grid-cols-2">
                <div className="space-y-1">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Original
                  </p>
                  <ImageCanvas src={item.pair.original_url} showMasks={false} />
                  <p className="text-[11px] text-muted-foreground">
                    Category: {item.pair.original_category ?? "—"}
                  </p>
                </div>
                <div className="space-y-1">
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Counterfactual
                  </p>
                  <ImageCanvas src={item.pair.counterfactual_url} showMasks={false} />
                  <p className="text-[11px] text-muted-foreground">
                    Replacement: {item.pair.replacement_category ?? "—"}
                  </p>
                </div>
              </div>
            ) : item.media_url || item.video_url ? (
              item.video_url ? (
                <VideoPlayer src={item.video_url} />
              ) : (
                <ImageCanvas src={item.media_url} boxes={item.boxes ?? []} masks={item.masks ?? []} />
              )
            ) : (
              <EmptyState icon={ImageOff} title="No media" description="This item has no attached media reference." compact />
            )}
          </CardContent>
        </Card>
      )}

      {!isTemporal ? (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle>Review Decision</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="grid gap-3 sm:grid-cols-2">
              <div className="space-y-1.5">
                <Label htmlFor="review-verdict">Corrected verdict</Label>
                <Select
                  id="review-verdict"
                  value={verdict}
                  onChange={(e) => setVerdict(e.target.value as Verdict | "")}
                  options={[
                    { value: "", label: "No change" },
                    ...VERDICTS.map((v) => ({ value: v, label: humanizeEnum(v) })),
                  ]}
                />
              </div>
              <div className="space-y-1.5">
                <Label htmlFor="review-label">Corrected label</Label>
                <Input
                  id="review-label"
                  value={correctedLabel}
                  onChange={(e) => setCorrectedLabel(e.target.value)}
                  placeholder="Reference label"
                />
              </div>
            </div>

            <div className="flex items-center justify-between">
              <span className="text-xs text-muted-foreground">Accept model prediction</span>
              <Switch checked={accepted} onCheckedChange={setAccepted} />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="review-notes">
                Notes {requireNotes ? <span className="text-contradicted">*</span> : null}
              </Label>
              <Textarea
                id="review-notes"
                value={notes}
                onChange={(e) => setNotes(e.target.value)}
                placeholder="Reviewer notes…"
                className="min-h-[64px]"
              />
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="review-reviewer">Reviewed by</Label>
              <Input
                id="review-reviewer"
                value={reviewer}
                onChange={(e) => setReviewer(e.target.value)}
              />
            </div>

            <SubmitRow
              submitting={submitting}
              error={error}
              done={done}
              disabled={requireNotes && !notes.trim()}
              onSubmit={() => void submitReview()}
            />
          </CardContent>
        </Card>
      ) : (
        <div className="space-y-3">
          <div className="space-y-1.5">
            <Label htmlFor="temporal-notes">Notes</Label>
            <Textarea
              id="temporal-notes"
              value={notes}
              onChange={(e) => setNotes(e.target.value)}
              placeholder="Reviewer notes…"
              className="min-h-[56px]"
            />
          </div>
          {error ? (
            <div className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2.5">
              <p className="text-xs text-contradicted">{error}</p>
            </div>
          ) : null}
          {done ? (
            <div className="flex items-center gap-2 rounded-md border border-supported/40 bg-supported/5 p-2.5">
              <Check className="h-3.5 w-3.5 text-supported" />
              <p className="text-xs text-supported">Temporal annotation saved.</p>
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}

function TemporalReview({
  item,
  submitting,
  onSubmit,
}: {
  item: AnnotationItem;
  submitting: boolean;
  onSubmit: (segments: TemporalSegment[]) => void;
}) {
  const src = item.video_url ?? item.media_url ?? null;
  const [currentTime, setCurrentTime] = React.useState(0);
  const [start, setStart] = React.useState<number | null>(null);
  const [end, setEnd] = React.useState<number | null>(null);
  const [description, setDescription] = React.useState("");
  const [entities, setEntities] = React.useState("");
  const [segments, setSegments] = React.useState<TemporalSegment[]>(item.segments ?? []);

  const addSegment = () => {
    if (start === null || end === null || end <= start) return;
    setSegments((prev) => [
      ...prev,
      {
        start,
        end,
        description: description.trim() || null,
        entities: entities
          .split(",")
          .map((e) => e.trim())
          .filter(Boolean),
        order: prev.length + 1,
        verified: false,
      },
    ]);
    setStart(null);
    setEnd(null);
    setDescription("");
    setEntities("");
  };

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2">
          <Clock className="h-3.5 w-3.5 text-accent" /> Temporal Annotation
        </CardTitle>
      </CardHeader>
      <CardContent className="space-y-3">
        <VideoPlayer src={src} onTimeUpdate={setCurrentTime} emptyLabel="No video available for this item" />

        <div className="flex flex-wrap items-center gap-2 rounded-md border border-border bg-surface-muted/30 px-3 py-2">
          <span className="font-mono text-xs tabular-nums text-foreground">
            {formatTimestamp(currentTime)}
          </span>
          <Button variant="outline" size="sm" onClick={() => setStart(currentTime)}>
            Mark start
          </Button>
          <Button variant="outline" size="sm" onClick={() => setEnd(currentTime)}>
            Mark end
          </Button>
          <span className="text-[11px] text-muted-foreground">
            {start !== null ? `start ${formatTimestamp(start)}` : "start —"} ·{" "}
            {end !== null ? `end ${formatTimestamp(end)}` : "end —"}
          </span>
        </div>

        <div className="grid gap-3 sm:grid-cols-2">
          <div className="space-y-1.5">
            <Label htmlFor="segment-desc">Event description</Label>
            <Input
              id="segment-desc"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              placeholder="What happens in this interval?"
            />
          </div>
          <div className="space-y-1.5">
            <Label htmlFor="segment-entities">Participating entities</Label>
            <Input
              id="segment-entities"
              value={entities}
              onChange={(e) => setEntities(e.target.value)}
              placeholder="person, bicycle"
            />
          </div>
        </div>

        <Button
          variant="outline"
          size="sm"
          className="gap-1.5"
          onClick={addSegment}
          disabled={start === null || end === null || end <= start}
        >
          <Plus className="h-3.5 w-3.5" /> Add segment
        </Button>

        <Separator />

        {segments.length === 0 ? (
          <p className="text-xs text-muted-foreground">No segments added yet.</p>
        ) : (
          <ul className="space-y-1.5">
            {segments.map((segment, index) => (
              <li
                key={`${segment.start}-${segment.end}-${index}`}
                className="flex items-start justify-between gap-2 rounded-md border border-border bg-surface-muted/30 px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="font-mono text-[11px] text-muted-foreground">
                    {formatTimestamp(segment.start)} → {formatTimestamp(segment.end)}
                    {segment.order ? ` · #${segment.order}` : ""}
                  </p>
                  <p className="truncate text-xs text-foreground">
                    {segment.description ?? "No description"}
                  </p>
                  {segment.entities && segment.entities.length > 0 ? (
                    <div className="mt-1 flex flex-wrap gap-1">
                      {segment.entities.map((entity) => (
                        <Badge key={entity} variant="outline" className="text-[10px]">
                          {entity}
                        </Badge>
                      ))}
                    </div>
                  ) : null}
                </div>
                <Button
                  variant="ghost"
                  size="icon-sm"
                  aria-label="Remove segment"
                  onClick={() => setSegments((prev) => prev.filter((_, i) => i !== index))}
                >
                  <Trash2 />
                </Button>
              </li>
            ))}
          </ul>
        )}

        <Button
          className="w-full gap-2"
          onClick={() => onSubmit(segments)}
          loading={submitting}
          disabled={submitting || segments.length === 0}
        >
          <Send className="h-3.5 w-3.5" /> Save Temporal Annotation
        </Button>
      </CardContent>
    </Card>
  );
}

function SubmitRow({
  submitting,
  error,
  done,
  disabled,
  onSubmit,
}: {
  submitting: boolean;
  error: string | null;
  done: boolean;
  disabled: boolean;
  onSubmit: () => void;
}) {
  return (
    <div className="space-y-2">
      {error ? (
        <div className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2.5">
          <p className="text-xs text-contradicted">{error}</p>
        </div>
      ) : null}
      {done ? (
        <div className="flex items-center gap-2 rounded-md border border-supported/40 bg-supported/5 p-2.5">
          <Check className="h-3.5 w-3.5 text-supported" />
          <p className="text-xs text-supported">Review saved.</p>
        </div>
      ) : null}
      <Button className="w-full gap-2" onClick={onSubmit} loading={submitting} disabled={submitting || disabled}>
        <Send className="h-3.5 w-3.5" /> Save Review
      </Button>
    </div>
  );
}

function ReadOnly({ label, value }: { label: string; value: string }) {
  return (
    <div className="space-y-0.5">
      <p className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">{label}</p>
      <p className="whitespace-pre-wrap text-xs leading-relaxed text-foreground">{value}</p>
    </div>
  );
}
