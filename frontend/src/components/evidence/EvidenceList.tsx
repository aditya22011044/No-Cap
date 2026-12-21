import {
  Box,
  Clock,
  FileText,
  Layers,
  ScanSearch,
  Sparkles,
  type LucideIcon,
} from "lucide-react";
import { cn, formatPercent, formatTimestamp } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import type { EvidenceRecord } from "@/types";

const EVIDENCE_ICON: Record<string, LucideIcon> = {
  DETECTION: ScanSearch,
  SEGMENTATION: Layers,
  IMAGE_TEXT_SIM: Sparkles,
  SCENE_GRAPH_TRIPLET: Box,
  REGION_DESCRIPTION: FileText,
  VIDEO_FRAME: Clock,
  QUESTION_PREMISE: FileText,
  RETRIEVED_DOCUMENT: FileText,
  CAPTION: FileText,
  ANNOTATION: FileText,
  MODEL_PREDICTION: Sparkles,
  CALIBRATION: Sparkles,
};

export interface EvidenceListProps {
  evidence: EvidenceRecord[];
  selectedId?: string | null;
  onSelect?: (evidenceId: string) => void;
  /** When provided (video workspaces), clicking temporal evidence seeks the player. */
  onSeek?: (seconds: number) => void;
  className?: string;
  emptyLabel?: string;
}

/** Scrollable evidence references returned by the verification agent. */
export function EvidenceList({
  evidence,
  selectedId,
  onSelect,
  onSeek,
  className,
  emptyLabel = "No visual evidence was returned for this analysis.",
}: EvidenceListProps) {
  if (evidence.length === 0) {
    return (
      <p className={cn("rounded-md border border-dashed border-border/70 p-3 text-xs text-muted-foreground", className)}>
        {emptyLabel}
      </p>
    );
  }

  return (
    <ul className={cn("flex flex-col gap-1.5", className)}>
      {evidence.map((item) => {
        const Icon = EVIDENCE_ICON[item.type] ?? Box;
        const selected = selectedId === item.evidence_id;
        const hasTimestamp = item.frame_timestamp !== null && item.frame_timestamp !== undefined;
        return (
          <li key={item.evidence_id}>
            <button
              type="button"
              onClick={() => {
                onSelect?.(item.evidence_id);
                if (hasTimestamp && onSeek) onSeek(item.frame_timestamp as number);
              }}
              className={cn(
                "flex w-full items-start gap-2.5 rounded-md border p-2.5 text-left transition-colors",
                selected
                  ? "border-accent/60 bg-accent/5"
                  : "border-border bg-surface-muted/30 hover:bg-surface-muted/60",
              )}
            >
              <span className="mt-0.5 flex h-6 w-6 shrink-0 items-center justify-center rounded border border-border bg-surface">
                <Icon className="h-3.5 w-3.5 text-accent" />
              </span>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="text-xs font-medium text-foreground">
                    {item.label ?? item.type.replace(/_/g, " ")}
                  </span>
                  <Badge variant="outline" className="text-[10px]">
                    {item.type.replace(/_/g, " ")}
                  </Badge>
                  {item.score !== null && item.score !== undefined ? (
                    <Badge variant="muted" className="text-[10px]">
                      score <span className="ml-1 font-mono">{item.score.toFixed(2)}</span>
                    </Badge>
                  ) : null}
                  {item.similarity !== null && item.similarity !== undefined ? (
                    <Badge variant="muted" className="text-[10px]">
                      sim <span className="ml-1 font-mono">{formatPercent(item.similarity, 0)}</span>
                    </Badge>
                  ) : null}
                  {hasTimestamp ? (
                    <Badge
                      variant={item.timestamp_verified ? "supported" : "insufficient"}
                      className="text-[10px]"
                    >
                      {formatTimestamp(item.frame_timestamp)}
                      <span className="ml-1">
                        {item.timestamp_verified ? "verified" : "estimated"}
                      </span>
                    </Badge>
                  ) : null}
                </div>
                {item.description ? (
                  <p className="mt-1 line-clamp-2 text-xs leading-relaxed text-muted-foreground">
                    {item.description}
                  </p>
                ) : null}
              </div>
            </button>
          </li>
        );
      })}
    </ul>
  );
}
