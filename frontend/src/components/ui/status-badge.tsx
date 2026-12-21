import { AlertTriangle, CheckCircle2, CircleDashed, HelpCircle, Loader2, XCircle } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { Verdict } from "@/types";

type Tone = "supported" | "contradicted" | "insufficient" | "unavailable" | "accent" | "muted";

interface StatusStyle {
  tone: Tone;
  Icon: LucideIcon;
  label: string;
}

export const VERDICT_STYLE: Record<Verdict, StatusStyle> = {
  SUPPORTED: { tone: "supported", Icon: CheckCircle2, label: "Supported" },
  CONTRADICTED: { tone: "contradicted", Icon: XCircle, label: "Contradicted" },
  INSUFFICIENT_EVIDENCE: { tone: "insufficient", Icon: AlertTriangle, label: "Insufficient Evidence" },
};

const MODEL_STATE_STYLE: Record<string, StatusStyle> = {
  NOT_PREPARED: { tone: "unavailable", Icon: CircleDashed, label: "Not Prepared" },
  NOT_TRAINED: { tone: "unavailable", Icon: CircleDashed, label: "Not Trained" },
  CHECKPOINT_AVAILABLE: { tone: "insufficient", Icon: AlertTriangle, label: "Checkpoint Available" },
  TRAINING: { tone: "accent", Icon: Loader2, label: "Training" },
  TRAINED: { tone: "accent", Icon: CheckCircle2, label: "Trained" },
  READY: { tone: "supported", Icon: CheckCircle2, label: "Ready" },
  LOADED: { tone: "supported", Icon: CheckCircle2, label: "Loaded" },
  INCOMPATIBLE: { tone: "contradicted", Icon: XCircle, label: "Incompatible" },
  ERROR: { tone: "contradicted", Icon: XCircle, label: "Error" },
};

const DATASET_STATE_STYLE: Record<string, StatusStyle> = {
  unavailable: { tone: "unavailable", Icon: CircleDashed, label: "Unavailable" },
  incomplete: { tone: "insufficient", Icon: AlertTriangle, label: "Incomplete" },
  validated: { tone: "supported", Icon: CheckCircle2, label: "Validated" },
};

const JOB_STATE_STYLE: Record<string, StatusStyle> = {
  queued: { tone: "muted", Icon: CircleDashed, label: "Queued" },
  running: { tone: "accent", Icon: Loader2, label: "Running" },
  completed: { tone: "supported", Icon: CheckCircle2, label: "Completed" },
  failed: { tone: "contradicted", Icon: XCircle, label: "Failed" },
  cancelled: { tone: "unavailable", Icon: CircleDashed, label: "Cancelled" },
  idle: { tone: "muted", Icon: CircleDashed, label: "Idle" },
};

const TONE_BADGE: Record<Tone, "supported" | "contradicted" | "insufficient" | "unavailable" | "accent" | "muted"> = {
  supported: "supported",
  contradicted: "contradicted",
  insufficient: "insufficient",
  unavailable: "unavailable",
  accent: "accent",
  muted: "muted",
};

function iconColor(tone: Tone): string {
  switch (tone) {
    case "supported":
      return "text-supported";
    case "contradicted":
      return "text-contradicted";
    case "insufficient":
      return "text-insufficient";
    case "unavailable":
      return "text-unavailable";
    case "accent":
      return "text-accent";
    default:
      return "text-muted-foreground";
  }
}

export type StatusKind = "model" | "dataset" | "job" | "verdict" | "generic";

export interface StatusBadgeProps {
  kind: StatusKind;
  value: string | null | undefined;
  className?: string;
}

/** A status chip that always pairs an icon + text label with its color. */
export function StatusBadge({ kind, value, className }: StatusBadgeProps) {
  if (value === null || value === undefined) {
    return (
      <StatusChip tone="unavailable" Icon={HelpCircle} label="Not Evaluated" className={className} />
    );
  }

  let style: StatusStyle | undefined;
  if (kind === "verdict") style = VERDICT_STYLE[value as Verdict];
  else if (kind === "model") style = MODEL_STATE_STYLE[value];
  else if (kind === "dataset") style = DATASET_STATE_STYLE[value];
  else if (kind === "job") style = JOB_STATE_STYLE[value];

  if (!style) {
    style = { tone: "muted", Icon: CircleDashed, label: value };
  }

  return <StatusChip tone={style.tone} Icon={style.Icon} label={style.label} className={className} />;
}

function StatusChip({
  tone,
  Icon,
  label,
  className,
}: {
  tone: Tone;
  Icon: LucideIcon;
  label: string;
  className?: string;
}) {
  return (
    <Badge variant={TONE_BADGE[tone]} className={cn("gap-1", className)}>
      <Icon className={cn("h-3 w-3", iconColor(tone), Icon === Loader2 && "animate-spin")} />
      <span>{label}</span>
    </Badge>
  );
}
