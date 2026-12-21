import type { ReactNode } from "react";
import { BarChart3 } from "lucide-react";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { cn } from "@/lib/utils";

/* Shared chart palette — resolved from theme CSS variables at render time. */
export const chartColors = {
  accent: "hsl(var(--sticker-red))",
  supported: "hsl(var(--sticker-green))",
  contradicted: "hsl(var(--sticker-red))",
  insufficient: "hsl(var(--sticker-yellow))",
  purple: "hsl(var(--sticker-purple))",
  unavailable: "hsl(var(--unavailable))",
  grid: "hsl(var(--border))",
  axis: "hsl(var(--muted-foreground))",
  foreground: "hsl(var(--foreground))",
};

export const CHART_SERIES = [
  chartColors.insufficient,
  chartColors.supported,
  chartColors.accent,
  chartColors.purple,
  chartColors.foreground,
  chartColors.axis,
];

export interface ChartFrameProps {
  title: string;
  description?: string;
  available: boolean;
  emptyHint?: string;
  emptyLabel?: string;
  actions?: ReactNode;
  height?: number;
  className?: string;
  children: ReactNode;
}

/**
 * Consistent chart container that renders an explicit "Not Evaluated" panel
 * whenever the underlying artifact is absent. We never fabricate chart data.
 */
export function ChartFrame({
  title,
  description,
  available,
  emptyHint,
  emptyLabel = "Not Evaluated",
  actions,
  height = 260,
  className,
  children,
}: ChartFrameProps) {
  return (
    <Card className={cn("flex flex-col", className)}>
      <CardHeader className="flex-row items-start justify-between space-y-0">
        <div className="space-y-0.5">
          <CardTitle>{title}</CardTitle>
          {description ? <CardDescription>{description}</CardDescription> : null}
        </div>
        {actions}
      </CardHeader>
      <CardContent>
        {available ? (
          <div style={{ height }}>{children}</div>
        ) : (
          <NotEvaluated label={emptyLabel} hint={emptyHint} height={height} />
        )}
      </CardContent>
    </Card>
  );
}

export function NotEvaluated({
  label = "Not Evaluated",
  hint,
  height,
  className,
}: {
  label?: string;
  hint?: string;
  height?: number;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center gap-2 rounded-none border-[1.5px] border-dashed border-border bg-surface-muted/30 px-4 text-center",
        className,
      )}
      style={{ height }}
    >
      <div className="flex h-9 w-9 items-center justify-center rounded-none border border-border bg-background">
        <BarChart3 className="h-4 w-4 text-primary" />
      </div>
      <p className="font-mono text-[11px] font-semibold uppercase tracking-[0.18em] text-muted-foreground">
        {label}
      </p>
      {hint ? <p className="max-w-xs text-[11px] text-muted-foreground">{hint}</p> : null}
    </div>
  );
}

interface TooltipPayloadItem {
  name?: string | number;
  value?: number | string;
  color?: string;
  dataKey?: string | number;
}

export interface ChartTooltipProps {
  active?: boolean;
  label?: string | number;
  payload?: TooltipPayloadItem[];
  unit?: string;
  labelFormatter?: (label: string | number) => string;
  valueFormatter?: (value: number | string, name: string) => string;
}

/** Themed tooltip shared by all charts. */
export function ChartTooltip({
  active,
  label,
  payload,
  unit = "",
  labelFormatter,
  valueFormatter,
}: ChartTooltipProps) {
  if (!active || !payload || payload.length === 0) return null;
  return (
    <div className="rounded-none border-2 border-foreground bg-background px-2.5 py-1.5 text-xs shadow-panel">
      {label !== undefined && label !== null ? (
        <p className="mb-1 font-mono font-bold uppercase text-foreground">
          {labelFormatter ? labelFormatter(label) : label}
        </p>
      ) : null}
      <div className="space-y-0.5">
        {payload.map((item, index) => (
          <div key={`${item.dataKey ?? index}`} className="flex items-center justify-between gap-3">
            <span className="flex items-center gap-1.5 text-muted-foreground">
              <span
                className="inline-block h-2 w-2"
                style={{ background: item.color ?? chartColors.accent }}
              />
              {String(item.name ?? item.dataKey ?? "")}
            </span>
            <span className="font-mono tabular-nums text-foreground">
              {valueFormatter
                ? valueFormatter(item.value ?? "", String(item.name ?? ""))
                : `${item.value}${unit}`}
            </span>
          </div>
        ))}
      </div>
    </div>
  );
}

export function isChartData(value: unknown): boolean {
  return Array.isArray(value) ? value.length > 0 : Boolean(value);
}
