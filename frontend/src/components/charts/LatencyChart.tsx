import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LatencyPoint } from "@/types";
import { ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface LatencyChartProps {
  data?: LatencyPoint[] | null;
  title?: string;
  description?: string;
}

/** Inference latency percentiles per model. */
export function LatencyChart({ data, title = "Inference Latency", description }: LatencyChartProps) {
  const rows = (data ?? []).filter((d) => d.p50_ms !== null || d.p90_ms !== null || d.mean_ms !== null);
  return (
    <ChartFrame
      title={title}
      description={description ?? "End-to-end latency (ms) per component."}
      available={rows.length > 0}
      emptyHint="No latency artifact found."
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 24, left: -16 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="model"
            stroke={chartColors.axis}
            fontSize={10}
            tickLine={false}
            interval={0}
            angle={-18}
            textAnchor="end"
            height={48}
            axisLine={{ stroke: chartColors.grid }}
          />
          <YAxis
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={48}
          />
          <Tooltip
            cursor={{ fill: "hsl(var(--muted) / 0.4)" }}
            content={<ChartTooltip unit=" ms" />}
          />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Bar dataKey="p50_ms" name="p50" fill={chartColors.accent} radius={[3, 3, 0, 0]} maxBarSize={26} />
          <Bar dataKey="p90_ms" name="p90" fill={chartColors.insufficient} radius={[3, 3, 0, 0]} maxBarSize={26} />
          <Bar dataKey="p99_ms" name="p99" fill={chartColors.contradicted} radius={[3, 3, 0, 0]} maxBarSize={26} />
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
