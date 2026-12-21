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
import type { MultiLabelMetrics } from "@/types";
import { CHART_SERIES, ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface MultiLabelF1Props {
  data?: MultiLabelMetrics | null;
  title?: string;
  description?: string;
}

/** Per-label F1 for the multi-label hallucination classifier. */
export function MultiLabelF1({
  data,
  title = "Multi-Label F1",
  description,
}: MultiLabelF1Props) {
  const labels = data?.labels ?? [];
  const values = data?.per_label_f1 ?? [];
  const rows = labels.map((label, i) => ({ label, f1: values[i] ?? null })).filter((r) => r.f1 !== null);
  const available = rows.length > 0;

  return (
    <ChartFrame
      title={title}
      description={
        description ??
        (data && (data.macro_f1 !== null || data.micro_f1 !== null)
          ? `Macro F1 ${data.macro_f1?.toFixed(3) ?? "—"} · Micro F1 ${data.micro_f1?.toFixed(3) ?? "—"}`
          : "Per-label F1 for hallucination categories.")
      }
      available={available}
      emptyHint="No multi-label evaluation artifact found."
      height={300}
    >
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 20, bottom: 4, left: 96 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" horizontal={false} />
          <XAxis
            type="number"
            domain={[0, 1]}
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={{ stroke: chartColors.grid }}
          />
          <YAxis
            type="category"
            dataKey="label"
            stroke={chartColors.axis}
            fontSize={10}
            width={92}
            tickLine={false}
            axisLine={false}
          />
          <Tooltip
            cursor={{ fill: "hsl(var(--muted) / 0.4)" }}
            content={<ChartTooltip valueFormatter={(v) => Number(v).toFixed(3)} />}
          />
          <Bar dataKey="f1" name="F1" radius={[0, 3, 3, 0]} maxBarSize={16}>
            {rows.map((entry, index) => (
              <Cell key={entry.label} fill={CHART_SERIES[index % CHART_SERIES.length]} />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
