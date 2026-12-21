import { FileCheck2 } from "lucide-react";
import { cn } from "@/lib/utils";
import { EmptyState } from "@/components/common/EmptyState";
import type { CorrectedResponse as CorrectedResponseType } from "@/types";

export interface CorrectedResponseProps {
  corrected: CorrectedResponseType | string | null | undefined;
  className?: string;
}

function normalise(
  corrected: CorrectedResponseType | string | null | undefined,
): CorrectedResponseType | null {
  if (!corrected) return null;
  if (typeof corrected === "string") return { text: corrected };
  return corrected;
}

/**
 * Displays the agent's corrected response. When the backend supplies a diff we
 * render insert/delete segments; otherwise we show the corrected text verbatim.
 */
export function CorrectedResponse({ corrected, className }: CorrectedResponseProps) {
  const value = normalise(corrected);

  if (!value || !value.text) {
    return (
      <EmptyState
        icon={FileCheck2}
        title="No corrected response"
        description="The agent did not produce a corrected response for this analysis."
        compact
        className={className}
      />
    );
  }

  const hasDiff = Array.isArray(value.diff) && value.diff.length > 0;

  return (
    <div className={cn("rounded border border-border bg-surface-muted/40 p-3.5", className)}>
      <div className="mb-2 flex items-center gap-2">
        <FileCheck2 className="h-3.5 w-3.5 text-accent" />
        <span className="font-mono text-[10px] font-semibold uppercase tracking-[0.16em] text-muted-foreground">
          Corrected, Evidence-Linked
        </span>
        {value.changed === false ? (
          <span className="font-mono text-[10px] text-muted-foreground">· unchanged</span>
        ) : null}
      </div>

      {hasDiff ? (
        <p className="whitespace-pre-wrap text-[13px] leading-relaxed">
          {value.diff!.map((segment, i) => (
            <span
              key={i}
              className={cn(
                segment.op === "insert" &&
                  "rounded-sm border border-border/80 bg-foreground/10 px-1 py-0.5 text-foreground font-medium",
                segment.op === "delete" &&
                  "rounded-sm bg-contradicted/15 px-1 py-0.5 text-contradicted line-through decoration-contradicted/80",
                segment.op === "equal" && "text-foreground/90",
              )}
            >
              {segment.text}
            </span>
          ))}
        </p>
      ) : (
        <p className="whitespace-pre-wrap text-[13px] leading-relaxed text-foreground">{value.text}</p>
      )}

      {value.rationale ? (
        <p className="mt-2.5 border-t border-border/70 pt-2 font-mono text-[11px] leading-relaxed text-muted-foreground">
          {value.rationale}
        </p>
      ) : null}
    </div>
  );
}
