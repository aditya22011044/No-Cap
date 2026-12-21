import type { ReactNode } from "react";
import { cn } from "@/lib/utils";
import { Card } from "@/components/ui/card";
import { StatusBadge, type StatusKind } from "@/components/ui/status-badge";
import { Skeleton } from "@/components/ui/skeleton";

export interface MetricCardProps {
  label: string;
  value: ReactNode;
  hint?: string;
  icon?: ReactNode;
  loading?: boolean;
  /** When provided, renders a StatusBadge beneath the value. */
  statusKind?: StatusKind;
  statusValue?: string | null;
  tone?: "default" | "supported" | "contradicted" | "insufficient" | "unavailable";
  className?: string;
}

const toneRing: Record<NonNullable<MetricCardProps["tone"]>, string> = {
  default: "border-border",
  supported: "border-supported border-t-4 border-t-supported",
  contradicted: "border-contradicted border-t-4 border-t-contradicted",
  insufficient: "border-insufficient border-t-4 border-t-insufficient",
  unavailable: "border-border",
};

/** Compact KPI tile used across dashboards. */
export function MetricCard({
  label,
  value,
  hint,
  icon,
  loading,
  statusKind,
  statusValue,
  tone = "default",
  className,
}: MetricCardProps) {
  return (
    <Card className={cn("p-4", toneRing[tone], className)}>
      <div className="flex items-start justify-between gap-2">
        <p className="font-mono text-[10px] font-semibold uppercase tracking-[0.14em] text-muted-foreground">
          {label}
        </p>
        {icon ? <span className="text-muted-foreground">{icon}</span> : null}
      </div>
      {loading ? (
        <Skeleton className="mt-2 h-8 w-16" />
      ) : (
        <div className="mt-2 font-display text-3xl leading-none tracking-wide tabular-nums text-foreground">
          {value}
        </div>
      )}
      {statusKind && statusValue !== undefined ? (
        <div className="mt-2">
          <StatusBadge kind={statusKind} value={statusValue} />
        </div>
      ) : null}
      {hint ? <p className="mt-1.5 text-[11px] leading-relaxed text-muted-foreground">{hint}</p> : null}
    </Card>
  );
}
