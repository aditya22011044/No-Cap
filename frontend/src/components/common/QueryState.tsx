import type { ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";
import { cn, errorMessage } from "@/lib/utils";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { EmptyState } from "./EmptyState";

export interface QueryStateProps {
  isLoading?: boolean;
  isError?: boolean;
  error?: unknown;
  onRetry?: () => void;
  isEmpty?: boolean;
  emptyTitle?: string;
  emptyDescription?: string;
  /** Number of skeleton rows shown while loading. */
  skeletonRows?: number;
  className?: string;
  children: ReactNode;
}

/**
 * Standard loading / error / empty / content switch so every page reports state
 * consistently and never renders fabricated data while a query is unresolved.
 */
export function QueryState({
  isLoading,
  isError,
  error,
  onRetry,
  isEmpty,
  emptyTitle = "No data",
  emptyDescription,
  skeletonRows = 4,
  className,
  children,
}: QueryStateProps) {
  if (isLoading) {
    return (
      <div className={cn("space-y-3", className)}>
        {Array.from({ length: skeletonRows }).map((_, i) => (
          <Skeleton key={i} className="h-14 w-full" />
        ))}
      </div>
    );
  }

  if (isError) {
    return (
      <div className={cn("rounded-none border-2 border-contradicted bg-contradicted/10 p-5", className)}>
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-4 w-4 text-contradicted" />
          <div className="flex-1">
            <p className="font-display text-sm uppercase tracking-wider text-foreground">
              Unable to load data
            </p>
            <p className="mt-1 font-mono text-xs text-muted-foreground">{errorMessage(error)}</p>
          </div>
          {onRetry ? (
            <Button variant="outline" size="sm" onClick={onRetry} className="gap-1.5">
              <RefreshCw className="h-3.5 w-3.5" /> Retry
            </Button>
          ) : null}
        </div>
      </div>
    );
  }

  if (isEmpty) {
    return <EmptyState title={emptyTitle} description={emptyDescription} className={className} />;
  }

  return <>{children}</>;
}
