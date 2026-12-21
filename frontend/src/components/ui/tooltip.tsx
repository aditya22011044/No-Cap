import * as React from "react";
import { cn } from "@/lib/utils";

interface TooltipContextValue {
  delayDuration: number;
}

const TooltipContext = React.createContext<TooltipContextValue>({ delayDuration: 200 });

export function TooltipProvider({
  children,
  delayDuration = 200,
}: {
  children: React.ReactNode;
  delayDuration?: number;
}) {
  return (
    <TooltipContext.Provider value={{ delayDuration }}>{children}</TooltipContext.Provider>
  );
}

export interface TooltipProps {
  content: React.ReactNode;
  children: React.ReactElement;
  side?: "top" | "bottom" | "left" | "right";
  className?: string;
}

/**
 * Lightweight, dependency-free tooltip. Positions itself relative to its
 * trigger and is dismissed on blur/leave/escape.
 */
export function Tooltip({ content, children, side = "top", className }: TooltipProps) {
  const { delayDuration } = React.useContext(TooltipContext);
  const [open, setOpen] = React.useState(false);
  const timer = React.useRef<ReturnType<typeof setTimeout> | null>(null);

  const show = () => {
    timer.current = setTimeout(() => setOpen(true), delayDuration);
  };
  const hide = () => {
    if (timer.current) clearTimeout(timer.current);
    setOpen(false);
  };

  React.useEffect(
    () => () => {
      if (timer.current) clearTimeout(timer.current);
    },
    [],
  );

  const position =
    side === "bottom"
      ? "top-full left-1/2 -translate-x-1/2 mt-2"
      : side === "left"
        ? "right-full top-1/2 -translate-y-1/2 mr-2"
        : side === "right"
          ? "left-full top-1/2 -translate-y-1/2 ml-2"
          : "bottom-full left-1/2 -translate-x-1/2 mb-2";

  return (
    <span
      className="relative inline-flex"
      onMouseEnter={show}
      onMouseLeave={hide}
      onFocus={show}
      onBlur={hide}
    >
      {children}
      {open ? (
        <span
          role="tooltip"
          className={cn(
            "pointer-events-none absolute z-50 max-w-xs whitespace-normal rounded-md border border-border glass px-2.5 py-1.5 text-xs text-foreground shadow-panel animate-fade-in",
            position,
            className,
          )}
        >
          {content}
        </span>
      ) : null}
    </span>
  );
}
