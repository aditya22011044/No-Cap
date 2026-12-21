import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { PerClassMetric } from "@/types";
import { CHART_SERIES, ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface PerClassF1Props {
  data?: PerClassMetric[] | null;
  title?: string;
  description?: string;
}

/** Per-class F1 bars. */
export function PerClassF1({ data, title = "Per-Class F1", description }: PerClassF1Props) {
  const rows = (data ?? []).filter((d) => d.f1 !== null && d.f1 !== undefined);

  return (
    <ChartFrame
      title={title}
      description={description ?? "Macro-averaged per-class F1 on the test split."}
      available={rows.length > 0}
      emptyHint="No per-class evaluation artifact found."
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 24, left: -16 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="label"
            stroke={chartColors.axis}
            fontSize={10}
            tickLine={false}
            interval={0}
            angle={-20}
            textAnchor="end"
            height={48}
            axisLine={{ stroke: chartColors.grid }}
          />
          <YAxis
            domain={[0, 1]}
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={40}
          />
          <Tooltip
            cursor={{ fill: "hsl(var(--muted) / 0.4)" }}
            content={
              <ChartTooltip valueFormatter={(v) => Number(v).toFixed(3)} />
            }
          />
          <Bar dataKey="f1" name="F1" radius={[3, 3, 0, 0]} maxBarSize={44}>
            {rows.map((entry, index) => (
              <Cell key={entry.label} fill={CHART_SERIES[index % CHART_SERIES.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
