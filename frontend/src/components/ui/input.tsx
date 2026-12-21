import * as React from "react";
import { cn } from "@/lib/utils";

export type InputProps = React.InputHTMLAttributes<HTMLInputElement>;

const Input = React.forwardRef<HTMLInputElement, InputProps>(({ className, type, ...props }, ref) => (
  <input
    ref={ref}
    type={type}
    className={cn(
      "flex h-9 w-full rounded-none border-[1.5px] border-input bg-background px-3 py-1 font-mono text-xs text-foreground transition-colors placeholder:text-muted-foreground focus-ring disabled:cursor-not-allowed disabled:opacity-50 file:mr-3 file:rounded-none file:border file:border-border file:bg-secondary file:px-2 file:py-0.5 file:text-xs file:font-medium file:text-secondary-foreground",
      className,
    )}
    {...props}
  />
));
Input.displayName = "Input";

export { Input };
