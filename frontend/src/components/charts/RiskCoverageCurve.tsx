import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { RiskCoveragePoint } from "@/types";
import { ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface RiskCoverageCurveProps {
  data?: RiskCoveragePoint[] | null;
  title?: string;
  description?: string;
}

/** Selective-prediction risk–coverage curve. */
export function RiskCoverageCurve({
  data,
  title = "Risk–Coverage Curve",
  description,
}: RiskCoverageCurveProps) {
  const points = data ?? [];
  return (
    <ChartFrame
      title={title}
      description={description ?? "Selective prediction: error rate vs. coverage."}
      available={points.length > 0}
      emptyHint="No risk–coverage artifact found. Calibrate the model to produce this curve."
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{ top: 8, right: 12, bottom: 4, left: -16 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" />
          <XAxis
            dataKey="coverage"
            type="number"
            domain={[0, 1]}
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={{ stroke: chartColors.grid }}
            label={{ value: "Coverage", position: "insideBottom", offset: -2, fontSize: 10, fill: chartColors.axis }}
          />
          <YAxis
            type="number"
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={40}
          />
          <Tooltip content={<ChartTooltip valueFormatter={(v) => Number(v).toFixed(3)} />} />
          <Line
            type="monotone"
            dataKey="risk"
            name="Risk"
            stroke={chartColors.contradicted}
            strokeWidth={2}
            dot={{ r: 2.5, fill: chartColors.contradicted }}
            connectNulls
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
