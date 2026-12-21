import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-none font-display text-sm uppercase tracking-wider transition-all focus-ring disabled:pointer-events-none disabled:opacity-45 [&_svg]:size-4 [&_svg]:shrink-0",
  {
    variants: {
      variant: {
        default:
          "bg-primary text-primary-foreground border-2 border-background brutal-btn-shadow hover:brightness-105",
        secondary:
          "bg-surface-raised text-foreground border-2 border-foreground/80 brutal-btn-shadow hover:bg-foreground hover:text-background",
        outline:
          "border-2 border-foreground/80 bg-background text-foreground brutal-btn-shadow hover:bg-foreground hover:text-background",
        ghost:
          "border border-transparent font-mono text-xs hover:border-border hover:bg-surface-muted hover:text-foreground",
        destructive:
          "bg-destructive text-destructive-foreground border-2 border-background brutal-btn-shadow hover:brightness-110",
        metallic:
          "border-2 border-border bg-surface-raised text-foreground hover:border-primary hover:text-primary",
        link: "font-mono text-xs text-primary underline-offset-4 hover:underline",
      },
      size: {
        default: "h-10 px-5 py-2 text-[15px]",
        sm: "h-8 px-3.5 text-xs tracking-[0.12em]",
        lg: "h-12 px-7 text-base tracking-[0.1em]",
        icon: "h-9 w-9",
        "icon-sm": "h-7 w-7",
      },
    },
    defaultVariants: { variant: "default", size: "default" },
  },
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  loading?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, loading, children, disabled, ...props }, ref) => (
    <button
      ref={ref}
      className={cn(buttonVariants({ variant, size }), className)}
      disabled={disabled || loading}
      {...props}
    >
      {loading ? (
        <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-current border-t-transparent" />
      ) : null}
      {children}
    </button>
  ),
);
Button.displayName = "Button";

export { Button, buttonVariants };
