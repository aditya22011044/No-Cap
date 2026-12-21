import type { ReactNode } from "react";
import type { LucideIcon } from "lucide-react";
import { Inbox } from "lucide-react";
import { cn } from "@/lib/utils";

export interface EmptyStateProps {
  title: string;
  description?: string;
  icon?: LucideIcon;
  action?: ReactNode;
  className?: string;
  compact?: boolean;
}

/** Neutral "no data" placeholder. Never implies a result that was not produced. */
export function EmptyState({
  title,
  description,
  icon: Icon = Inbox,
  action,
  className,
  compact,
}: EmptyStateProps) {
  return (
    <div
      className={cn(
        "flex flex-col items-center justify-center rounded-none border-[1.5px] border-dashed border-border text-center bg-surface-muted/30",
        compact ? "gap-1.5 p-5" : "gap-2.5 p-10",
        className,
      )}
    >
      <div className="flex h-9 w-9 items-center justify-center rounded-none border border-border bg-background">
        <Icon className="h-4 w-4 text-primary" />
      </div>
      <p className="font-display text-lg uppercase tracking-wider text-foreground">{title}</p>
      {description ? (
        <p className="max-w-sm text-xs leading-relaxed text-muted-foreground">{description}</p>
      ) : null}
      {action ? <div className="mt-1">{action}</div> : null}
    </div>
  );
}
