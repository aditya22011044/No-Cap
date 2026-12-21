import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { LossCurvePoint } from "@/types";
import { ChartFrame, ChartTooltip, chartColors } from "./ChartFrame";

export interface LossCurveProps {
  data?: LossCurvePoint[] | null;
  title?: string;
  description?: string;
}

/** Training / validation loss over epochs. */
export function LossCurve({ data, title = "Training Loss", description }: LossCurveProps) {
  const points = data ?? [];
  const hasVal = points.some((p) => p.val_loss !== null && p.val_loss !== undefined);

  return (
    <ChartFrame
      title={title}
      description={description ?? "Loss curve from the training artifact."}
      available={points.length > 0}
      emptyHint="No loss curve artifact found. Train the model to produce this curve."
    >
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={points} margin={{ top: 8, right: 12, bottom: 4, left: -12 }}>
          <CartesianGrid stroke={chartColors.grid} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="epoch"
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={{ stroke: chartColors.grid }}
          />
          <YAxis
            stroke={chartColors.axis}
            fontSize={11}
            tickLine={false}
            axisLine={false}
            width={48}
          />
          <Tooltip content={<ChartTooltip labelFormatter={(l) => `Epoch ${l}`} />} />
          <Legend wrapperStyle={{ fontSize: 11 }} />
          <Line
            type="monotone"
            dataKey="train_loss"
            name="Train"
            stroke={chartColors.accent}
            strokeWidth={2}
            dot={false}
            connectNulls
          />
          {hasVal ? (
            <Line
              type="monotone"
              dataKey="val_loss"
              name="Validation"
              stroke={chartColors.supported}
              strokeWidth={2}
              dot={false}
              strokeDasharray="4 3"
              connectNulls
            />
          ) : null}
        </LineChart>
      </ResponsiveContainer>
    </ChartFrame>
  );
}
