import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Filter, Network, Search } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Select } from "@/components/ui/select";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { StatusBadge } from "@/components/ui/status-badge";
import { EvidenceGraph } from "@/components/evidence/EvidenceGraph";
import { EvidenceList } from "@/components/evidence/EvidenceList";
import { ClaimCard } from "@/components/evidence/ClaimCard";
import { PageHeader } from "@/components/common/PageHeader";
import { EmptyState } from "@/components/common/EmptyState";
import { QueryState } from "@/components/common/QueryState";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";
import { formatDateTime, humanizeEnum } from "@/lib/utils";
import type { AnalysisResponse } from "@/types";

export default function EvidenceExplorer() {
  const [selectedId, setSelectedId] = React.useState<string | null>(null);
  const [search, setSearch] = React.useState("");
  const [manualId, setManualId] = React.useState("");
  const [typeFilter, setTypeFilter] = React.useState<string>("all");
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
  const filtered = items.filter((item) => {
    if (!search.trim()) return true;
    const haystack = `${item.analysis_id} ${item.summary ?? ""} ${item.question ?? ""}`.toLowerCase();
    return haystack.includes(search.toLowerCase());
  });

  const result = detail.data ?? null;

  const evidenceTypes = React.useMemo(() => {
    const set = new Set<string>();
    for (const record of result?.evidence ?? []) set.add(record.type);
    return ["all", ...Array.from(set)];
  }, [result]);

  const visibleEvidence = React.useMemo(
    () =>
      (result?.evidence ?? []).filter(
        (record) => typeFilter === "all" || record.type === typeFilter,
      ),
    [result, typeFilter],
  );

  const loadManual = () => {
    const id = manualId.trim();
    if (id) setSelectedId(id);
  };

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Workspace"
        title="Evidence Explorer"
        description="Inspect the claim–evidence graph of a stored analysis: claims on the left, the supporting and contradicting evidence on the right. Only returned records are shown."
      />

      <div className="grid gap-4 xl:grid-cols-[320px_minmax(0,1fr)]">
        <Card className="h-fit">
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Search className="h-3.5 w-3.5 text-accent" /> Analyses
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="flex gap-2">
              <Input
                placeholder="Analysis ID…"
                value={manualId}
                onChange={(e) => setManualId(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") loadManual();
                }}
              />
              <Button variant="outline" size="sm" onClick={loadManual} disabled={!manualId.trim()}>
                Load
              </Button>
            </div>

            <Input
              placeholder="Filter history…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />

            <Separator />

            <QueryState
              isLoading={history.isLoading}
              isError={history.isError}
              error={history.error}
              onRetry={() => void history.refetch()}
              isEmpty={!history.isLoading && filtered.length === 0}
              emptyTitle="No analyses"
              emptyDescription="Run a verification first; completed analyses appear here."
              skeletonRows={4}
            >
              <ScrollArea className="max-h-[60vh] pr-1">
                <ul className="space-y-1.5">
                  {filtered.map((item) => {
                    const active = item.analysis_id === selectedId;
                    return (
                      <li key={item.analysis_id}>
                        <button
                          type="button"
                          onClick={() => {
                            setSelectedId(item.analysis_id);
                            setSelectedClaimId(null);
                            setSelectedEvidenceId(null);
                          }}
                          className={`flex w-full flex-col gap-1 rounded-md border px-3 py-2 text-left transition-colors ${
                            active
                              ? "border-accent/60 bg-accent/5"
                              : "border-border bg-surface-muted/30 hover:bg-surface-muted/60"
                          }`}
                        >
                          <span className="flex items-center justify-between gap-2">
                            <span className="truncate text-xs text-foreground">
                              {item.summary ?? item.question ?? item.analysis_id}
                            </span>
                            <StatusBadge kind="verdict" value={item.overall_verdict ?? null} />
                          </span>
                          <span className="text-[10px] text-muted-foreground">
                            {item.media_type ?? "—"} · {formatDateTime(item.created_at)}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
              </ScrollArea>
            </QueryState>
          </CardContent>
        </Card>

        <div className="min-w-0 space-y-4">
          {!selectedId ? (
            <Card>
              <CardContent className="p-6">
                <EmptyState
                  icon={Network}
                  title="Select an analysis"
                  description="Choose an analysis from the list, or paste an analysis ID, to explore its evidence graph."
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
            >
              {result ? (
                <>
                  <Card>
                    <CardHeader className="flex-row items-center justify-between space-y-0 pb-3">
                      <CardTitle className="flex items-center gap-2">
                        <Network className="h-3.5 w-3.5 text-accent" /> Claim–Evidence Graph
                      </CardTitle>
                      <div className="flex items-center gap-1.5">
                        <Badge variant="outline">{result.claims.length} claims</Badge>
                        <Badge variant="outline">{result.evidence.length} evidence</Badge>
                      </div>
                    </CardHeader>
                    <CardContent>
                      <EvidenceGraph
                        analysis={result}
                        selectedClaimId={selectedClaimId}
                        onSelectClaim={(id) =>
                          setSelectedClaimId(id === selectedClaimId ? null : id)
                        }
                        onSelectEvidence={(id) =>
                          setSelectedEvidenceId(id === selectedEvidenceId ? null : id)
                        }
                      />
                    </CardContent>
                  </Card>

                  <div className="grid gap-4 lg:grid-cols-2">
                    <Card>
                      <CardHeader className="pb-2">
                        <CardTitle>Claims</CardTitle>
                      </CardHeader>
                      <CardContent>
                        {result.claims.length === 0 ? (
                          <EmptyState
                            title="No claims"
                            description="This analysis produced no decomposable claims."
                            compact
                          />
                        ) : (
                          <div className="space-y-2">
                            {result.claims.map((claim, index) => (
                              <ClaimCard
                                key={claim.claim_id}
                                claim={claim}
                                index={index}
                                selected={selectedClaimId === claim.claim_id}
                                onSelect={(id) =>
                                  setSelectedClaimId(id === selectedClaimId ? null : id)
                                }
                              />
                            ))}
                          </div>
                        )}
                      </CardContent>
                    </Card>

                    <Card>
                      <CardHeader className="flex-row items-center justify-between space-y-0 pb-2">
                        <CardTitle className="flex items-center gap-2">
                          <Filter className="h-3.5 w-3.5 text-accent" /> Evidence
                        </CardTitle>
                        <Select
                          value={typeFilter}
                          onChange={(e) => setTypeFilter(e.target.value)}
                          options={evidenceTypes.map((type) => ({
                            value: type,
                            label: type === "all" ? "All types" : humanizeEnum(type),
                          }))}
                          className="h-7 w-auto text-xs"
                        />
                      </CardHeader>
                      <CardContent>
                        <EvidenceList
                          evidence={visibleEvidence}
                          selectedId={selectedEvidenceId}
                          onSelect={(id) =>
                            setSelectedEvidenceId(id === selectedEvidenceId ? null : id)
                          }
                          emptyLabel="No evidence records of this type."
                        />
                      </CardContent>
                    </Card>
                  </div>
                </>
              ) : null}
            </QueryState>
          )}
        </div>
      </div>
    </div>
  );
}
