import { cn } from "@/lib/utils";
import { ChartFrame } from "./ChartFrame";

export interface ConfusionMatrixProps {
  labels?: string[] | null;
  matrix?: number[][] | null;
  title?: string;
  description?: string;
}

/** Confusion matrix rendered as a themed heat grid (no fabricated cells). */
export function ConfusionMatrix({
  labels,
  matrix,
  title = "Confusion Matrix",
  description,
}: ConfusionMatrixProps) {
  const rows = matrix ?? [];
  const cols = labels ?? [];
  const available = rows.length > 0 && cols.length > 0;

  const max = available
    ? Math.max(1, ...rows.flat().map((v) => (typeof v === "number" ? v : 0)))
    : 1;

  return (
    <ChartFrame
      title={title}
      description={description ?? "Predicted vs. reference verdicts."}
      available={available}
      emptyHint="No evaluation artifact found. Run model evaluation to populate this matrix."
      height={Math.max(220, cols.length * 44 + 70)}
    >
      <div className="flex h-full flex-col justify-center">
        <div className="overflow-x-auto">
          <table className="mx-auto border-separate border-spacing-1">
            <thead>
              <tr>
                <th className="w-24" />
                {cols.map((c) => (
                  <th
                    key={c}
                    className="pb-1 text-center text-[10px] font-medium uppercase tracking-wider text-muted-foreground"
                  >
                    {c.replace(/_/g, " ")}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((row, i) => (
                <tr key={cols[i] ?? i}>
                  <td className="pr-2 text-right text-[10px] font-medium uppercase tracking-wider text-muted-foreground">
                    {cols[i]?.replace(/_/g, " ") ?? i}
                  </td>
                  {row.map((value, j) => {
                    const intensity = typeof value === "number" ? value / max : 0;
                    return (
                      <td key={j} className="text-center">
                        <div
                          className={cn(
                            "flex h-10 w-14 items-center justify-center rounded border border-border font-mono text-xs tabular-nums",
                          )}
                          style={{
                            background: `hsl(var(--accent) / ${Math.max(0.06, intensity * 0.65)})`,
                          }}
                          title={`${cols[i]} → ${cols[j]}: ${value}`}
                        >
                          {value}
                        </div>
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-center text-[10px] text-muted-foreground">
          Rows = reference · Columns = predicted
        </p>
      </div>
    </ChartFrame>
  );
}
