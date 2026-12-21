import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { History, Search } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Badge } from "@/components/ui/badge";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { StatusBadge } from "@/components/ui/status-badge";
import { AnalysisResultsPanel } from "@/components/evidence/AnalysisResultsPanel";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import { formatDateTime, formatDuration, humanizeEnum, truncate } from "@/lib/utils";
import { VERDICTS } from "@/types";
import type { AnalysisResponse } from "@/types";

/**
 * Analysis History — a browser over every persisted analysis record.
 *
 * The list is read from `GET /history`; selecting a row loads the full stored
 * response from `GET /history/{id}` and renders it with the shared results
 * panel (verdict, claims, evidence, corrected response, provenance). Nothing is
 * synthesised: rows and detail reflect only what the backend returned.
 */
export default function AnalysisHistory() {
  const [selectedId, setSelectedId] = React.useState<string | null>(null);
  const [search, setSearch] = React.useState("");
  const [mediaFilter, setMediaFilter] = React.useState("all");
  const [verdictFilter, setVerdictFilter] = React.useState("all");
  const [selectedClaimId, setSelectedClaimId] = React.useState<string | null>(null);
  const [selectedEvidenceId, setSelectedEvidenceId] = React.useState<string | null>(null);

  const history = useQuery({
    queryKey: queryKeys.history,
    queryFn: async ({ signal }) => api.history(signal),
    staleTime: 30_000,
  });

  const detail = useQuery<AnalysisResponse>({
    queryKey: selectedId ? queryKeys.historyDetail(selectedId) : ["history", "none"],
    queryFn: ({ signal }) => api.historyDetail(selectedId as string, signal),
    enabled: Boolean(selectedId),
  });

  const items = history.data?.items ?? [];

  const mediaTypes = React.useMemo(() => {
    const set = new Set<string>();
    for (const item of items) if (item.media_type) set.add(item.media_type);
    return ["all", ...Array.from(set)];
  }, [items]);

  const filtered = React.useMemo(
    () =>
      items.filter((item) => {
        if (mediaFilter !== "all" && item.media_type !== mediaFilter) return false;
        if (verdictFilter !== "all" && (item.overall_verdict ?? "none") !== verdictFilter) return false;
        if (!search.trim()) return true;
        const haystack = `${item.analysis_id} ${item.summary ?? ""} ${item.question ?? ""}`.toLowerCase();
        return haystack.includes(search.toLowerCase());
      }),
    [items, mediaFilter, verdictFilter, search],
  );

  const result = detail.data ?? null;

  const selectRow = (id: string) => {
    setSelectedId(id);
    setSelectedClaimId(null);
    setSelectedEvidenceId(null);
  };

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="System"
        title="Analysis History"
        description="Browse every stored analysis. Select a record to inspect its verdict, claims, evidence, corrected response and provenance. Only persisted backend records are listed."
        actions={
          <Badge variant="outline" className="font-mono">
            {filtered.length} / {items.length} records
          </Badge>
        }
      />

      <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,420px)]">
        <Card className="h-fit">
          <CardHeader className="space-y-3 pb-3">
            <CardTitle className="flex items-center gap-2">
              <History className="h-3.5 w-3.5 text-accent" /> Stored Analyses
            </CardTitle>
            <div className="flex flex-wrap gap-2">
              <div className="relative min-w-[180px] flex-1">
                <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  className="pl-8"
                  placeholder="Search by ID, summary or question…"
                  value={search}
                  onChange={(e) => setSearch(e.target.value)}
                />
              </div>
              <Select
                value={mediaFilter}
                onChange={(e) => setMediaFilter(e.target.value)}
                options={mediaTypes.map((type) => ({
                  value: type,
                  label: type === "all" ? "All media" : humanizeEnum(type),
                }))}
                className="h-9 w-auto text-xs"
              />
              <Select
                value={verdictFilter}
                onChange={(e) => setVerdictFilter(e.target.value)}
                options={[
                  { value: "all", label: "All verdicts" },
                  ...VERDICTS.map((v) => ({ value: v, label: humanizeEnum(v) })),
                ]}
                className="h-9 w-auto text-xs"
              />
            </div>
          </CardHeader>
          <CardContent>
            <QueryState
              isLoading={history.isLoading}
              isError={history.isError}
              error={history.error}
              onRetry={() => void history.refetch()}
              isEmpty={!history.isLoading && filtered.length === 0}
              emptyTitle="No analyses"
              emptyDescription="Run a verification first; completed analyses are persisted and appear here."
              skeletonRows={6}
            >
              <ScrollArea className="max-h-[62vh]">
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Analysis</TableHead>
                      <TableHead>Media</TableHead>
                      <TableHead>Verdict</TableHead>
                      <TableHead>Duration</TableHead>
                      <TableHead>Created</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {filtered.map((item) => (
                      <TableRow
                        key={item.analysis_id}
                        onClick={() => selectRow(item.analysis_id)}
                        data-state={item.analysis_id === selectedId ? "selected" : undefined}
                        className="cursor-pointer"
                      >
                        <TableCell className="max-w-[260px]">
                          <div className="flex flex-col gap-0.5">
                            <span className="truncate text-xs text-foreground">
                              {truncate(item.summary ?? item.question ?? item.analysis_id, 70)}
                            </span>
                            <span className="font-mono text-[10px] text-muted-foreground">
                              {item.analysis_id}
                            </span>
                          </div>
                        </TableCell>
                        <TableCell className="text-xs text-muted-foreground">
                          {item.media_type ? humanizeEnum(item.media_type) : "—"}
                        </TableCell>
                        <TableCell>
                          <StatusBadge kind="verdict" value={item.overall_verdict ?? null} />
                        </TableCell>
                        <TableCell className="font-mono text-xs tabular-nums text-muted-foreground">
                          {formatDuration(item.processing_time_ms)}
                        </TableCell>
                        <TableCell className="whitespace-nowrap text-xs text-muted-foreground">
                          {formatDateTime(item.created_at)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </ScrollArea>
            </QueryState>
          </CardContent>
        </Card>

        <div className="min-w-0">
          {!selectedId ? (
            <Card>
              <CardContent className="p-6">
                <EmptyState
                  icon={History}
                  title="Select an analysis"
                  description="Choose a record from the table to review its full verdict, claims, evidence and corrected response."
                />
              </CardContent>
            </Card>
          ) : (
            <QueryState
              isLoading={detail.isLoading}
              isError={detail.isError}
              error={detail.error}
              onRetry={() => void detail.refetch()}
              isEmpty={!detail.isLoading && !result}
              emptyTitle="Analysis not found"
              emptyDescription="The backend returned no record for this analysis ID."
              skeletonRows={5}
            >
              <AnalysisResultsPanel
                result={result}
                selectedClaimId={selectedClaimId}
                onSelectClaim={(id) => setSelectedClaimId(id === selectedClaimId ? null : id)}
                selectedEvidenceId={selectedEvidenceId}
                onSelectEvidence={(id) => setSelectedEvidenceId(id === selectedEvidenceId ? null : id)}
              />
            </QueryState>
          )}
        </div>
      </div>
    </div>
  );
}
