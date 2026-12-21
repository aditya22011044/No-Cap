import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { CalibrationPoint } from "@/types";
import { ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface ReliabilityDiagramProps {
  data?: CalibrationPoint[] | null;
  title?: string;
  description?: string;
  ece?: number | null;
}

/** Calibration reliability diagram (predicted confidence vs. empirical accuracy). */
export function ReliabilityDiagram({
  data,
  title = "Reliability Diagram",
  description,
  ece,
}: ReliabilityDiagramProps) {
  const points = data ?? [];
  const available = points.length > 0;

  return (
    <ChartFrame
      title={title}
      description={
        description ??
        (ece !== null && ece !== undefined
          ? `Expected Calibration Error: ${ece.toFixed(4)}`
          : "Predicted confidence vs. empirical accuracy.")
      }
      available={available}
      emptyHint="No calibration artifact found. Run the calibration stage to produce this diagram."
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{ top: 8, right: 12, bottom: 4, left: -16 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" />
          <XAxis
            dataKey="confidence"
            type="number"
            domain={[0, 1]}
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={{ stroke: chartColors.grid }}
            label={{ value: "Confidence", position: "insideBottom", offset: -2, fontSize: 10, fill: chartColors.axis }}
          />
          <YAxis
            type="number"
            domain={[0, 1]}
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={40}
          />
          <Tooltip content={<ChartTooltip valueFormatter={(v) => Number(v).toFixed(3)} />} />
          <ReferenceLine
            segment={[
              { x: 0, y: 0 },
              { x: 1, y: 1 },
            ]}
            stroke={chartColors.axis}
            strokeDasharray="4 4"
            ifOverflow="extendDomain"
          />
          <Line
            type="monotone"
            dataKey="accuracy"
            name="Accuracy"
            stroke={chartColors.accent}
            strokeWidth={2}
            dot={{ r: 3, fill: chartColors.accent }}
            connectNulls
          />
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
