import { Database, HardDriveDownload, Server } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { StatusBadge } from "@/components/ui/status-badge";
import { MetricCard } from "@/components/common/MetricCard";
import { PageHeader } from "@/components/common/PageHeader";
import { QueryState } from "@/components/common/QueryState";
import { useDatasets, useDatasetAudit, useRemoteStatus } from "@/hooks/useDatasets";
import { formatDateTime, humanizeEnum } from "@/lib/utils";
import type { DatasetStatus } from "@/types";

export default function DatasetIntelligence() {
  const datasets = useDatasets();
  const audit = useDatasetAudit();
  const remote = useRemoteStatus();

  const list = datasets.data ?? [];
  const validated = list.filter((d) => (d.audit_status ?? (d.available ? "validated" : "unavailable")) === "validated");
  const incomplete = list.filter((d) => d.audit_status === "incomplete");
  const unavailable = list.filter((d) => (d.audit_status ?? (d.available ? "validated" : "unavailable")) === "unavailable");
  const remoteCount = list.filter((d) => d.access === "remote").length;

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="Data"
        title="Dataset Intelligence"
        description="Audit of local and remote dataset availability. Statistics reflect the actual audit artifacts — nothing is hardcoded."
      />

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        <MetricCard label="Datasets" value={list.length || "—"} icon={<Database className="h-4 w-4" />} loading={datasets.isLoading} />
        <MetricCard label="Remote Sources" value={remoteCount} icon={<Server className="h-4 w-4" />} loading={datasets.isLoading} />
        <MetricCard label="Validated" value={validated.length} tone="supported" loading={datasets.isLoading} />
        <MetricCard label="Incomplete" value={incomplete.length} tone="insufficient" loading={datasets.isLoading} />
        <MetricCard label="Unavailable" value={unavailable.length} loading={datasets.isLoading} />
        <MetricCard label="Remote Reachable" value={(remote.data ?? []).filter((r) => r.reachable).length} loading={remote.isLoading} />
      </div>

      <Tabs defaultValue="catalogue">
        <TabsList>
          <TabsTrigger value="catalogue">Catalogue</TabsTrigger>
          <TabsTrigger value="audit">Audit</TabsTrigger>
          <TabsTrigger value="remote">Remote Sources</TabsTrigger>
        </TabsList>

        <TabsContent value="catalogue">
          <QueryState
            isLoading={datasets.isLoading}
            isError={datasets.isError}
            error={datasets.error}
            onRetry={() => void datasets.refetch()}
            isEmpty={!datasets.isLoading && list.length === 0}
            emptyTitle="No dataset inventory"
            emptyDescription="Run the dataset inventory job to populate this catalogue."
            skeletonRows={4}
          >
            <div className="grid gap-3 lg:grid-cols-2">
              {list.map((dataset) => (
                <DatasetCard key={dataset.name} dataset={dataset} />
              ))}
            </div>
          </QueryState>
        </TabsContent>

        <TabsContent value="audit">
          <QueryState
            isLoading={audit.isLoading}
            isError={audit.isError}
            error={audit.error}
            onRetry={() => void audit.refetch()}
            isEmpty={!audit.isLoading && (audit.data ?? []).length === 0}
            emptyTitle="No audit artifacts"
            emptyDescription="Run scripts/audit_datasets.py to produce a validation report."
            skeletonRows={4}
          >
            <div className="grid gap-3 lg:grid-cols-2">
              {(audit.data ?? []).map((dataset) => (
                <DatasetCard key={dataset.name} dataset={dataset} />
              ))}
            </div>
          </QueryState>
        </TabsContent>

        <TabsContent value="remote">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="flex items-center gap-2">
                <HardDriveDownload className="h-3.5 w-3.5 text-accent" /> Remote Source Status
              </CardTitle>
            </CardHeader>
            <CardContent>
              <QueryState
                isLoading={remote.isLoading}
                isError={remote.isError}
                error={remote.error}
                onRetry={() => void remote.refetch()}
                isEmpty={!remote.isLoading && (remote.data ?? []).length === 0}
                emptyTitle="No remote status"
                emptyDescription="The backend reported no remote (streaming) source reachability information."
                skeletonRows={3}
              >
                <Table>
                  <TableHeader>
                    <TableRow>
                      <TableHead>Dataset</TableHead>
                      <TableHead>Reachable</TableHead>
                      <TableHead className="text-right">Latency</TableHead>
                      <TableHead>Message</TableHead>
                      <TableHead className="text-right">Checked</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {(remote.data ?? []).map((entry) => (
                      <TableRow key={entry.dataset}>
                        <TableCell className="font-medium text-foreground">{entry.dataset}</TableCell>
                        <TableCell>
                          <StatusBadge
                            kind="generic"
                            value={entry.reachable === null ? null : entry.reachable ? "Reachable" : "Unreachable"}
                          />
                        </TableCell>
                        <TableCell className="text-right font-mono tabular-nums text-muted-foreground">
                          {entry.latency_ms === null || entry.latency_ms === undefined
                            ? "—"
                            : `${Math.round(entry.latency_ms)} ms`}
                        </TableCell>
                        <TableCell className="text-xs text-muted-foreground">{entry.message ?? "—"}</TableCell>
                        <TableCell className="text-right text-xs text-muted-foreground">
                          {formatDateTime(entry.checked_at)}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </QueryState>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}

function DatasetCard({ dataset }: { dataset: DatasetStatus }) {
  const state = dataset.audit_status ?? (dataset.available ? "validated" : "unavailable");

  return (
    <Card>
      <CardHeader className="flex-row items-start justify-between space-y-0 pb-3">
        <div className="space-y-0.5">
          <CardTitle className="normal-case tracking-normal">{dataset.name}</CardTitle>
          <p className="text-[11px] text-muted-foreground">
            {humanizeEnum(dataset.source ?? "unknown")} · {dataset.role ? humanizeEnum(dataset.role) : "role unknown"}
            {dataset.version ? ` · v${dataset.version}` : ""}
          </p>
        </div>
        <div className="flex flex-col items-end gap-1.5">
          <StatusBadge kind="dataset" value={state} />
          <Badge variant="outline" className="text-[10px]">
            {dataset.access ?? "—"}
          </Badge>
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs sm:grid-cols-3">
          <Field label="Media" value={dataset.media_count} />
          <Field label="Annotations" value={dataset.annotation_count} />
          <Field label="Validated" value={dataset.validated_sample_count} />
          <Field label="Missing" value={dataset.missing_files} tone="contradicted" />
          <Field label="Corrupted" value={dataset.corrupted_files} tone="contradicted" />
          <Field label="Duplicates" value={dataset.duplicate_media} tone="insufficient" />
        </div>

        <div className="flex flex-wrap gap-1.5">
          <Badge variant={dataset.streaming_compatible ? "supported" : "muted"} className="text-[10px]">
            {dataset.streaming_compatible ? "streaming compatible" : "streaming unknown"}
          </Badge>
          {dataset.network_status ? (
            <Badge variant="outline" className="text-[10px]">
              network: {dataset.network_status}
            </Badge>
          ) : null}
          {dataset.cache_usage_gb !== null && dataset.cache_usage_gb !== undefined ? (
            <Badge variant="outline" className="text-[10px]">
              cache: {dataset.cache_usage_gb.toFixed(2)} GB
            </Badge>
          ) : null}
        </div>

        {dataset.tasks && dataset.tasks.length > 0 ? (
          <div className="space-y-1">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">Tasks</p>
            <div className="flex flex-wrap gap-1">
              {dataset.tasks.map((task) => (
                <Badge key={task} variant="accent" className="text-[10px]">
                  {humanizeEnum(task)}
                </Badge>
              ))}
            </div>
          </div>
        ) : null}

        {dataset.usage && dataset.usage.length > 0 ? (
          <p className="text-[11px] text-muted-foreground">Used for: {dataset.usage.join(", ")}</p>
        ) : null}

        {dataset.notes ? <p className="text-[11px] text-muted-foreground">{dataset.notes}</p> : null}

        {dataset.error ? (
          <p className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2 text-[11px] text-contradicted">
            {dataset.error}
          </p>
        ) : null}
      </CardContent>
    </Card>
  );
}

function Field({
  label,
  value,
  tone,
}: {
  label: string;
  value: number | null | undefined;
  tone?: "supported" | "contradicted" | "insufficient";
}) {
  const color = tone && value ? `text-${tone}` : "text-foreground";
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <span className={`font-mono tabular-nums ${value === null || value === undefined ? "text-muted-foreground" : color}`}>
        {value === null || value === undefined ? "—" : value}
      </span>
    </div>
  );
}
