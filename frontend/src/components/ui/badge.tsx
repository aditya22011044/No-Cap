import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-none border px-2 py-0.5 font-mono text-[10.5px] font-semibold uppercase leading-4 tracking-wider transition-colors",
  {
    variants: {
      variant: {
        default: "border-border bg-secondary text-secondary-foreground",
        outline: "border-foreground/40 bg-background text-foreground",
        muted: "border-border bg-surface-muted text-muted-foreground",
        accent: "border-accent bg-accent text-accent-foreground",
        supported: "border-supported bg-supported/15 text-supported",
        contradicted: "border-contradicted bg-contradicted/15 text-contradicted",
        insufficient: "border-insufficient bg-insufficient/15 text-insufficient",
        unavailable: "border-border bg-surface-muted text-muted-foreground",
      },
    },
    defaultVariants: { variant: "default" },
  },
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLSpanElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <span className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
