import * as React from "react";
import { cn } from "@/lib/utils";

/** Native overflow container with refined, theme-aware scrollbars. */
const ScrollArea = React.forwardRef<HTMLDivElement, React.HTMLAttributes<HTMLDivElement>>(
  ({ className, children, ...props }, ref) => (
    <div ref={ref} className={cn("relative overflow-y-auto overflow-x-hidden", className)} {...props}>
      {children}
    </div>
  ),
);
ScrollArea.displayName = "ScrollArea";

const ScrollBar = ({ className, ...props }: React.HTMLAttributes<HTMLDivElement>) => (
  <div className={cn("hidden", className)} {...props} />
);

export { ScrollArea, ScrollBar };
