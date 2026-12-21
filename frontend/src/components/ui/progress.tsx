import type { HTMLAttributes } from "react";
import { cn, clamp01 } from "@/lib/utils";

interface ProgressProps extends HTMLAttributes<HTMLDivElement> {
  value?: number | null;
  indeterminate?: boolean;
}

/** Horizontal progress bar. `value` is a 0–1 ratio. */
export function Progress({ value, indeterminate, className, ...props }: ProgressProps) {
  const pct = indeterminate ? 100 : clamp01(value ?? 0) * 100;
  return (
    <div
      role="progressbar"
      aria-valuenow={indeterminate ? undefined : Math.round(pct)}
      className={cn(
        "relative h-2.5 w-full overflow-hidden rounded-none border border-border bg-background",
        className,
      )}
      {...props}
    >
      <div
        className={cn(
          "h-full rounded-none bg-sticker-yellow transition-[width] duration-500",
          indeterminate && "w-1/3 animate-[shimmer_1.6s_infinite]",
        )}
        style={indeterminate ? undefined : { width: `${pct}%` }}
      />
    </div>
  );
}
