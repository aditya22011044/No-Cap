import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import { QueryState } from "@/components/common/QueryState";
import { useModelReadiness } from "@/hooks/useModels";
import { useDatasets } from "@/hooks/useDatasets";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import { cn, formatDuration } from "@/lib/utils";
import type { Verdict } from "@/types";

type RunFilter = "ALL" | "CAP" | "SUS" | "NO CAP";

function formatRunDate(iso?: string | null): string {
  if (!iso) return "—";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso.toUpperCase();
  return date
    .toLocaleDateString("en-US", { month: "short", day: "2-digit" })
    .toUpperCase();
}

function verdictToStamp(verdict?: Verdict | null): {
  label: string;
  classes: string;
} {
  if (verdict === "SUPPORTED") {
    return {
      label: "NO CAP",
      classes: "bg-sticker-green text-[#080808]",
    };
  }
  if (verdict === "CONTRADICTED") {
    return {
      label: "CAP",
      classes: "bg-sticker-red text-[#080808]",
    };
  }
  if (verdict === "INSUFFICIENT_EVIDENCE") {
    return {
      label: "SUS",
      classes: "bg-sticker-yellow text-[#080808]",
    };
  }
  return {
    label: "N/A",
    classes: "bg-surface-muted text-muted-foreground border border-border",
  };
}

/**
 * Command Centre — Neo-brutalist system overview.
 *
 * Everything shown here is read from the backend. When an artifact or dataset
 * has not been produced yet, the corresponding section shows an explicit empty
 * state rather than fabricated numbers.
 */
export default function CommandCentre() {
  const readiness = useModelReadiness();
  const datasetsQuery = useDatasets();
  const [filter, setFilter] = React.useState<RunFilter>("ALL");

  const history = useQuery({
    queryKey: queryKeys.history,
    queryFn: ({ signal }) => api.history(signal),
    staleTime: 30_000,
  });

  const models = readiness.data ?? [];
  const readyCount = models.filter((model) => model.ready).length;

  const datasets = datasetsQuery.data ?? [];
  const availableDatasets = datasets.filter((dataset) => dataset.available).length;

  const items = React.useMemo(() => history.data?.items ?? [], [history.data?.items]);
  const supported = items.filter((item) => item.overall_verdict === "SUPPORTED").length;
  const contradicted = items.filter((item) => item.overall_verdict === "CONTRADICTED").length;
  const insufficient = items.filter(
    (item) => item.overall_verdict === "INSUFFICIENT_EVIDENCE",
  ).length;

  const groundedPct = items.length > 0 ? Math.round((supported / items.length) * 100) : 0;

  const filteredRuns = React.useMemo(() => {
    if (filter === "ALL") return items;
    if (filter === "CAP") return items.filter((i) => i.overall_verdict === "CONTRADICTED");
    if (filter === "SUS") return items.filter((i) => i.overall_verdict === "INSUFFICIENT_EVIDENCE");
    return items.filter((i) => i.overall_verdict === "SUPPORTED");
  }, [filter, items]);

  const filterOptions: RunFilter[] = supported > 0 ? ["ALL", "NO CAP", "CAP", "SUS"] : ["ALL", "CAP", "SUS"];

  return (
    <div className="space-y-8 pb-8">
      {/* Hero Banner + Floating Tilted Stickers */}
      <section className="relative flex flex-col gap-6 pt-2 lg:flex-row lg:items-start lg:gap-10">
        <div className="max-w-xl space-y-5">
          <h1 className="font-display text-[76px] uppercase leading-[0.88] tracking-tight sm:text-[96px] lg:text-[116px]">
            <span className="text-foreground">NO </span>
            <span className="text-sticker-yellow cap-hero-shadow">CAP.</span>
          </h1>

          <p className="max-w-lg text-base leading-relaxed text-foreground/85 sm:text-[17px]">
            We fact-check what AI says about your images and videos. Every verdict comes from the
            backend. No evidence means an empty state, never a made-up answer.
          </p>

          <div className="flex flex-wrap items-center gap-4 pt-1">
            <Link
              to="/image"
              className="inline-flex h-12 items-center justify-center border-2 border-[#080808] bg-sticker-yellow px-7 font-display text-[20px] uppercase tracking-wider text-[#080808] brutal-btn-shadow"
            >
              VERIFY RESPONSE
            </Link>
            <Link
              to="/evidence"
              className="inline-flex h-12 items-center justify-center border-2 border-foreground bg-background px-7 font-display text-[20px] uppercase tracking-wider text-foreground brutal-btn-shadow hover:bg-foreground hover:text-background"
            >
              OPEN EVIDENCE
            </Link>
          </div>
        </div>

        {/* Tilted Floating Counter Stickers */}
        <div className="relative flex shrink-0 items-start gap-5 self-start lg:pt-2">
          <div className="mt-6 -rotate-[4deg] border-2 border-[#080808] bg-sticker-purple px-5 py-3 text-white shadow-[4px_4px_0_#080808]">
            <p className="font-display text-[22px] uppercase leading-[1.02] tracking-wide sm:text-[26px]">
              {items.length} {items.length === 1 ? "RUN" : "RUNS"}
              <br />
              DEEP
            </p>
          </div>
          <div className="rotate-[4deg] border-2 border-[#080808] bg-sticker-green px-5 py-3 text-[#080808] shadow-[4px_4px_0_#080808]">
            <p className="font-display text-[22px] uppercase leading-[1.02] tracking-wide sm:text-[26px]">
              {contradicted} {contradicted === 1 ? "CAP" : "CAPS"}
              <br />
              CAUGHT
            </p>
          </div>
        </div>
      </section>

      {/* CAP-O-METER Hazard Bar */}
      <section className="border-[1.5px] border-border bg-surface/80 p-4 space-y-2.5">
        <div className="flex items-center justify-between font-mono text-[10.5px] font-medium uppercase tracking-[0.16em] text-muted-foreground">
          <span>CAP-O-METER / GROUNDED {items.length > 0 ? `${groundedPct}%` : "0%"}</span>
          {items.length > 0 ? (
            <span>
              {supported}/{items.length} VERIFIED
            </span>
          ) : null}
        </div>

        <div className="relative h-5 w-full overflow-hidden border-2 border-foreground/85 brutal-hazard">
          {items.length > 0 && groundedPct > 0 ? (
            <div
              className="h-full bg-sticker-green border-r-2 border-[#080808] transition-[width] duration-700"
              style={{ width: `${groundedPct}%` }}
            />
          ) : null}
        </div>

        <p className="font-mono text-[10px] uppercase tracking-[0.14em] text-muted-foreground">
          PIPELINE: CLAIMS &gt; DINO + SAM 2 &gt; CLIP RECHECK &gt; CALIBRATE &gt; CORRECT
        </p>
      </section>

      {/* 4 Color-Block Verdict & Crew KPI Cards */}
      <section className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <Link
          to="/history"
          className="group block border-2 border-[#080808] bg-sticker-green p-4 text-[#080808] brutal-block-shadow transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5"
        >
          <p className="font-mono text-[10px] font-bold uppercase tracking-[0.14em]">
            NO CAP / SUPPORTED
          </p>
          <p className="mt-2 font-display text-[54px] leading-none tabular-nums">
            {history.isLoading ? "—" : supported}
          </p>
          <p className="mt-2 text-xs font-medium">Backed by evidence.</p>
        </Link>

        <Link
          to="/history"
          className="group block border-2 border-[#080808] bg-sticker-red p-4 text-[#080808] brutal-block-shadow transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5"
        >
          <p className="font-mono text-[10px] font-bold uppercase tracking-[0.14em]">
            CAP / CONTRADICTED
          </p>
          <p className="mt-2 font-display text-[54px] leading-none tabular-nums">
            {history.isLoading ? "—" : contradicted}
          </p>
          <p className="mt-2 text-xs font-medium">Caught lying.</p>
        </Link>

        <Link
          to="/history"
          className="group block border-2 border-[#080808] bg-sticker-yellow p-4 text-[#080808] brutal-block-shadow transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5"
        >
          <p className="font-mono text-[10px] font-bold uppercase tracking-[0.14em]">
            SUS / INSUFFICIENT
          </p>
          <p className="mt-2 font-display text-[54px] leading-none tabular-nums">
            {history.isLoading ? "—" : insufficient}
          </p>
          <p className="mt-2 text-xs font-medium">Not enough proof.</p>
        </Link>

        <Link
          to="/models"
          className="group block border-2 border-[#080808] bg-sticker-purple p-4 text-white brutal-block-shadow transition-transform hover:-translate-x-0.5 hover:-translate-y-0.5"
        >
          <p className="font-mono text-[10px] font-bold uppercase tracking-[0.14em] text-white/95">
            CREW / MODELS READY
          </p>
          <p className="mt-2 font-display text-[54px] leading-none tabular-nums">
            {readiness.isLoading ? "—" : models.length ? `${readyCount}/${models.length}` : "0/0"}
          </p>
          <p className="mt-2 text-xs font-medium text-white/90">
            Datasets on disk: {datasets.length ? `${availableDatasets}/${datasets.length}` : "0/0"}.
          </p>
        </Link>
      </section>

      {/* RECENT RUNS */}
      <section className="space-y-4">
        <div className="space-y-3">
          <h2 className="font-display text-[28px] uppercase leading-none tracking-wide text-foreground">
            RECENT RUNS
          </h2>

          <div className="flex flex-wrap items-center gap-2">
            {filterOptions.map((option) => {
              const active = filter === option;
              return (
                <button
                  key={option}
                  type="button"
                  onClick={() => setFilter(option)}
                  className={cn(
                    "px-3.5 py-1 font-display text-xs uppercase tracking-wider transition-colors",
                    active
                      ? "border-2 border-sticker-yellow bg-sticker-yellow text-[#080808]"
                      : "border-[1.5px] border-foreground/70 bg-background text-foreground hover:bg-foreground hover:text-background",
                  )}
                >
                  {option}
                </button>
              );
            })}
          </div>
        </div>

        <QueryState
          isLoading={history.isLoading}
          isError={history.isError}
          error={history.error}
          onRetry={() => void history.refetch()}
          isEmpty={filteredRuns.length === 0}
          emptyTitle={items.length === 0 ? "No runs recorded yet" : `No ${filter} runs`}
          emptyDescription={
            items.length === 0
              ? "Run an image or video verification to populate the live audit log."
              : "Switch filters above to inspect other verdicts."
          }
          skeletonRows={4}
        >
          <div className="border-t border-border">
            {filteredRuns.slice(0, 6).map((item) => {
              const stamp = verdictToStamp(item.overall_verdict);
              const metaParts = [
                formatRunDate(item.created_at),
                item.media_type ? item.media_type.toUpperCase() : "CLAIM",
                item.processing_time_ms !== null && item.processing_time_ms !== undefined
                  ? formatDuration(item.processing_time_ms).toUpperCase()
                  : null,
              ].filter(Boolean);

              return (
                <Link
                  key={item.analysis_id}
                  to="/history"
                  className="flex items-center justify-between gap-4 border-b border-border py-3.5 transition-colors hover:bg-surface/70 px-1"
                >
                  <div className="min-w-0 space-y-1">
                    <p className="truncate text-[13.5px] font-medium text-foreground">
                      {item.question ?? item.summary ?? item.analysis_id}
                    </p>
                    <p className="font-mono text-[10.5px] uppercase tracking-wider text-muted-foreground">
                      {metaParts.join(" / ")}
                    </p>
                  </div>
                  <span
                    className={cn(
                      "shrink-0 px-2.5 py-1 font-display text-xs uppercase tracking-wider",
                      stamp.classes,
                    )}
                  >
                    {stamp.label}
                  </span>
                </Link>
              );
            })}
          </div>
        </QueryState>
      </section>

      {/* THE CREW */}
      <section className="space-y-3">
        <div className="flex items-center justify-between">
          <h2 className="font-display text-[28px] uppercase leading-none tracking-wide text-foreground">
            THE CREW
          </h2>
          <Link
            to="/models"
            className="font-mono text-[10.5px] uppercase tracking-wider text-muted-foreground hover:text-sticker-yellow"
          >
            Inspect registry →
          </Link>
        </div>

        <QueryState
          isLoading={readiness.isLoading}
          isError={readiness.isError}
          error={readiness.error}
          onRetry={() => void readiness.refetch()}
          isEmpty={models.length === 0}
          emptyTitle="No crew models registered"
          emptyDescription="Model manifests appear once checkpoints exist in the backend registry."
          skeletonRows={2}
        >
          <div className="flex flex-wrap gap-2.5">
            {models.map((model) => (
              <Link
                key={model.model_id}
                to="/models"
                title={`${model.model_id} — ${model.state}`}
                className={cn(
                  "border-[1.5px] px-3 py-1.5 font-mono text-[11px] transition-colors",
                  model.ready
                    ? "border-sticker-green bg-sticker-green/5 text-sticker-green hover:bg-sticker-green hover:text-[#080808]"
                    : model.state === "TRAINING" || model.state === "CHECKPOINT_AVAILABLE"
                      ? "border-sticker-yellow bg-sticker-yellow/5 text-sticker-yellow hover:bg-sticker-yellow hover:text-[#080808]"
                      : "border-border bg-surface text-muted-foreground hover:border-foreground hover:text-foreground",
                )}
              >
                {model.model_id}
              </Link>
            ))}
          </div>
        </QueryState>
      </section>
    </div>
  );
}
