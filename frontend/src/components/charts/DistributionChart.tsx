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
import type { DistributionPoint } from "@/types";
import { CHART_SERIES, ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface DistributionChartProps {
  data?: DistributionPoint[] | null;
  title?: string;
  description?: string;
}

/** Categorical distribution (e.g. claim types, hallucination categories). */
export function DistributionChart({
  data,
  title = "Dataset Distribution",
  description,
}: DistributionChartProps) {
  const rows = (data ?? []).filter((d) => typeof d.count === "number");
  return (
    <ChartFrame
      title={title}
      description={description ?? "Count of items per category."}
      available={rows.length > 0}
      emptyHint="No distribution artifact found."
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} margin={{ top: 8, right: 12, bottom: 28, left: -16 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="category"
            stroke={chartColors.axis}
            fontSize={10}
            tickLine={false}
            interval={0}
            angle={-22}
            textAnchor="end"
            height={52}
            axisLine={{ stroke: chartColors.grid }}
          />
          <YAxis
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={52}
            allowDecimals={false}
          />
          <Tooltip
            cursor={{ fill: "hsl(var(--muted) / 0.4)" }}
            content={<ChartTooltip />}
          />
          <Bar dataKey="count" name="Count" radius={[3, 3, 0, 0]} maxBarSize={40}>
            {rows.map((entry, index) => (
              <Cell key={entry.category} fill={CHART_SERIES[index % CHART_SERIES.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
