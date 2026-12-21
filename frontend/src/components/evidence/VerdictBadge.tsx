import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { VERDICT_STYLE } from "@/components/ui/status-badge";
import type { Verdict } from "@/types";

export interface VerdictBadgeProps {
  verdict: Verdict | null | undefined;
  className?: string;
  /** Show an explicit "Not Evaluated" chip when the verdict is null. */
  showEmpty?: boolean;
}

/**
 * Verdict chip. Always renders an icon + text label so the verdict is never
 * communicated by color alone.
 */
export function VerdictBadge({ verdict, className, showEmpty = true }: VerdictBadgeProps) {
  if (!verdict) {
    if (!showEmpty) return null;
    const TooltipIcon = VERDICT_STYLE.INSUFFICIENT_EVIDENCE.Icon;
    return (
      <Badge variant="unavailable" className={cn("gap-1", className)}>
        <TooltipIcon className="h-3 w-3" />
        <span>Not Evaluated</span>
      </Badge>
    );
  }
  const style = VERDICT_STYLE[verdict];
  const tone =
    verdict === "SUPPORTED"
      ? "supported"
      : verdict === "CONTRADICTED"
        ? "contradicted"
        : "insufficient";
  const Icon = style.Icon;
  return (
    <Badge variant={tone} className={cn("gap-1", className)}>
      <Icon className="h-3 w-3" />
      <span>{style.label}</span>
    </Badge>
  );
}
