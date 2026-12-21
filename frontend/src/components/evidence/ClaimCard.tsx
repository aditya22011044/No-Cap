import { ChevronRight } from "lucide-react";
import { cn, formatPercent } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { VerdictBadge } from "./VerdictBadge";
import type { Claim } from "@/types";

export interface ClaimCardProps {
  claim: Claim;
  index: number;
  selected?: boolean;
  onSelect?: (claimId: string) => void;
  className?: string;
}

/** A single claim with its verdict, categories, confidence bar and explanation. */
export function ClaimCard({ claim, index, selected, onSelect, className }: ClaimCardProps) {
  const confidence = claim.calibrated_confidence ?? claim.confidence ?? null;
  const barColor =
    claim.verdict === "SUPPORTED"
      ? "bg-supported"
      : claim.verdict === "CONTRADICTED"
        ? "bg-contradicted"
        : "bg-insufficient";

  return (
    <button
      type="button"
      onClick={() => onSelect?.(claim.claim_id)}
      className={cn(
        "group w-full rounded border p-3 text-left transition-colors",
        selected
          ? "border-accent/65 bg-accent/5 shadow-glow"
          : "border-border bg-surface-muted/35 hover:border-foreground/25 hover:bg-surface-muted/65",
        className,
      )}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex min-w-0 items-start gap-2">
          <span className="mt-0.5 font-mono text-[10.5px] text-muted-foreground">
            C{String(index + 1).padStart(2, "0")}
          </span>
          <p className="text-[13px] font-medium leading-snug text-foreground">“{claim.text}”</p>
        </div>
        <ChevronRight
          className={cn(
            "mt-0.5 h-4 w-4 shrink-0 text-muted-foreground transition-transform",
            selected && "translate-x-0.5 text-accent",
          )}
        />
      </div>

      <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <VerdictBadge verdict={claim.verdict} />
          {claim.claim_type ? <Badge variant="outline">{claim.claim_type}</Badge> : null}
          {claim.evidence_completeness !== null && claim.evidence_completeness !== undefined ? (
            <Badge variant="muted">
              evidence <span className="ml-1 font-mono">{formatPercent(claim.evidence_completeness, 0)}</span>
            </Badge>
          ) : null}
        </div>

        {confidence !== null ? (
          <div className="flex items-center gap-2">
            <span className="font-mono text-[11px] tabular-nums text-foreground/85">
              {confidence.toFixed(2)}
            </span>
            <span className="h-1 w-14 overflow-hidden rounded-full bg-surface-muted">
              <span
                className={cn("block h-full rounded-full transition-all", barColor)}
                style={{ width: `${Math.round(Math.max(0, Math.min(1, confidence)) * 100)}%` }}
              />
            </span>
          </div>
        ) : null}
      </div>

      {claim.hallucination_categories && claim.hallucination_categories.length > 0 ? (
        <div className="mt-2 flex flex-wrap gap-1">
          {claim.hallucination_categories.map((category) => (
            <Badge key={category} variant="contradicted" className="text-[10px]">
              {category.replace(/_/g, " ")}
            </Badge>
          ))}
        </div>
      ) : null}

      {claim.explanation ? (
        <p className="mt-2 font-mono text-[11px] leading-relaxed text-muted-foreground">
          {claim.explanation}
        </p>
      ) : null}
    </button>
  );
}
