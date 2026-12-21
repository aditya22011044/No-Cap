import * as React from "react";
import { Check, Copy, Cpu, Info, Terminal, TriangleAlert } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Separator } from "@/components/ui/separator";
import { Dialog, DialogClose, DialogContent, DialogFooter, DialogHeader, DialogTitle } from "@/components/ui/dialog";
import { StatusBadge } from "@/components/ui/status-badge";
import { PageHeader } from "@/components/common/PageHeader";
import { QueryState } from "@/components/common/QueryState";
import { useModels, useModelReadiness } from "@/hooks/useModels";
import { formatBytes, formatDateTime, humanizeEnum } from "@/lib/utils";
import type { ModelManifest, ModelReadiness } from "@/types";

const SLURM_SCRIPTS: Array<{ match: string; command: string }> = [
  { match: "claim_verifier", command: "sbatch slurm/05_train_claim_verifier.slurm" },
  { match: "hallucination_classifier", command: "sbatch slurm/06_train_hallucination_classifier.slurm" },
  { match: "uncertainty_classifier", command: "sbatch slurm/07_train_uncertainty_classifier.slurm" },
  { match: "grounding_verifier", command: "sbatch slurm/08_train_grounding_verifier.slurm" },
  { match: "video_verifier", command: "sbatch slurm/09_train_video_verifier.slurm" },
];

function slurmFor(modelId: string): string | null {
  const lower = modelId.toLowerCase();
  const found = SLURM_SCRIPTS.find((entry) => lower.includes(entry.match));
  return found ? found.command : null;
}

export default function ModelRegistry() {
  const models = useModels();
  const readiness = useModelReadiness();
  const [detail, setDetail] = React.useState<ModelManifest | null>(null);

  const list = models.data ?? [];
  const readinessById = React.useMemo(() => {
    const map = new Map<string, ModelReadiness>();
    for (const entry of readiness.data ?? []) map.set(entry.model_id, entry);
    return map;
  }, [readiness.data]);

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="System"
        title="Model Registry"
        description="Artifact state, checkpoints, validation metrics and readiness for every trainable component. Training is a manual GPU-cluster step — the frontend never submits jobs."
      />

      <div className="flex items-start gap-2 rounded-md border border-insufficient/40 bg-insufficient/5 p-3">
        <TriangleAlert className="mt-0.5 h-3.5 w-3.5 text-insufficient" />
        <p className="text-xs leading-relaxed text-muted-foreground">
          This page only displays registry state and provides the manual SLURM command for each model.
          It does not start, schedule or auto-submit training, and no model artifact is fabricated.
        </p>
      </div>

      <QueryState
        isLoading={models.isLoading}
        isError={models.isError}
        error={models.error}
        onRetry={() => void models.refetch()}
        isEmpty={!models.isLoading && list.length === 0}
        emptyTitle="No models registered"
        emptyDescription="The backend reports no model manifests yet. Train a component with its SLURM script to populate the registry."
        skeletonRows={4}
      >
        <div className="grid gap-4 lg:grid-cols-2">
          {list.map((model) => (
            <ModelCard
              key={model.model_id}
              model={model}
              readiness={readinessById.get(model.model_id) ?? null}
              onOpenDetail={() => setDetail(model)}
            />
          ))}
        </div>
      </QueryState>

      <Dialog open={detail !== null} onOpenChange={(open) => (!open ? setDetail(null) : undefined)}>
        {detail ? (
          <DialogContent>
            {detail ? <DialogClose onClose={() => setDetail(null)} /> : null}
            <DialogHeader>
              <DialogTitle>{detail.model_id}</DialogTitle>
            </DialogHeader>
            <ModelDetail model={detail} />
            <DialogFooter>
              <Button variant="outline" onClick={() => setDetail(null)}>
                Close
              </Button>
            </DialogFooter>
          </DialogContent>
        ) : null}
      </Dialog>
    </div>
  );
}

function ModelCard({
  model,
  readiness,
  onOpenDetail,
}: {
  model: ModelManifest;
  readiness: ModelReadiness | null;
  onOpenDetail: () => void;
}) {
  const [copied, setCopied] = React.useState(false);
  const command = model.slurm_command ?? slurmFor(model.model_id);

  const copy = () => {
    if (!command) return;
    void navigator.clipboard.writeText(command).then(
      () => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      },
      () => undefined,
    );
  };

  return (
    <Card>
      <CardHeader className="flex-row items-start justify-between space-y-0 pb-3">
        <div className="space-y-0.5">
          <CardTitle className="flex items-center gap-2 normal-case tracking-normal">
            <Cpu className="h-3.5 w-3.5 text-accent" /> {model.model_id}
          </CardTitle>
          <p className="text-[11px] text-muted-foreground">
            {model.purpose ? `${model.purpose} · ` : ""}
            {model.architecture ?? "Architecture not recorded"} · v{model.model_version}
          </p>
        </div>
        <div className="flex flex-col items-end gap-1.5">
          <StatusBadge kind="model" value={model.state} />
          {readiness ? (
            <Badge variant={readiness.ready ? "supported" : "muted"} className="text-[10px]">
              {readiness.ready ? "Ready" : "Not ready"}
            </Badge>
          ) : null}
        </div>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs sm:grid-cols-3">
          <Field label="Training" value={model.training_status ?? humanizeEnum(model.state)} />
          <Field
            label="Epoch"
            value={model.last_completed_epoch === null || model.last_completed_epoch === undefined ? "—" : String(model.last_completed_epoch)}
          />
          <Field label="Calibration" value={model.calibration_status ?? "—"} />
          <Field label="Device" value={model.loaded_device ?? "—"} />
          <Field label="Checkpoint" value={model.artifact_location ? "Available" : "—"} />
          <Field label="Artifact size" value={formatBytes(model.artifact_size_bytes)} />
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          {model.training_timestamp ? (
            <Badge variant="outline" className="text-[10px]">
              last checkpoint {formatDateTime(model.training_timestamp)}
            </Badge>
          ) : null}
          {model.calibration_status ? (
            <Badge variant="outline" className="text-[10px]">
              {humanizeEnum(model.calibration_status)}
            </Badge>
          ) : null}
        </div>

        {model.foundation_model_dependencies && model.foundation_model_dependencies.length > 0 ? (
          <div className="space-y-1">
            <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
              Foundation dependencies
            </p>
            <div className="flex flex-wrap gap-1">
              {model.foundation_model_dependencies.map((dep) => (
                <Badge key={dep} variant="accent" className="text-[10px]">
                  {dep}
                </Badge>
              ))}
            </div>
          </div>
        ) : null}

        <Separator />

        <div className="flex items-center justify-between gap-2">
          <Button variant="ghost" size="sm" className="gap-1.5" onClick={onOpenDetail}>
            <Info className="h-3.5 w-3.5" /> Details
          </Button>
          {command ? (
            <button
              type="button"
              onClick={copy}
              className="flex min-w-0 items-center gap-2 rounded-md border border-border bg-surface-muted/40 px-2.5 py-1.5 text-left font-mono text-[11px] text-muted-foreground transition-colors hover:border-accent/50"
              title="Copy SLURM command"
            >
              <Terminal className="h-3 w-3 shrink-0" />
              <span className="truncate">{command}</span>
              {copied ? <Check className="h-3 w-3 shrink-0 text-supported" /> : <Copy className="h-3 w-3 shrink-0" />}
            </button>
          ) : (
            <span className="text-[11px] text-muted-foreground">No training script mapped</span>
          )}
        </div>
      </CardContent>
    </Card>
  );
}

function ModelDetail({ model }: { model: ModelManifest }) {
  const command = model.slurm_command ?? slurmFor(model.model_id);
  return (
    <div className="max-h-[60vh] space-y-3 overflow-y-auto pr-1 text-xs">
      <DetailRow label="Model ID" value={model.model_id} mono />
      <DetailRow label="Version" value={model.model_version} mono />
      <DetailRow label="State" value={humanizeEnum(model.state)} />
      <DetailRow label="Architecture" value={model.architecture ?? "—"} />
      <DetailRow label="Artifact location" value={model.artifact_location ?? "—"} mono />
      <DetailRow label="Dataset version" value={model.dataset_version ?? "—"} />
      <DetailRow label="Dataset fingerprint" value={model.dataset_fingerprint ?? "—"} mono />
      <DetailRow label="Feature schema hash" value={model.feature_schema_hash ?? "—"} mono />
      <DetailRow label="Split manifest hash" value={model.split_manifest_hash ?? "—"} mono />
      <DetailRow label="File checksum" value={model.file_checksum ?? "—"} mono />
      <DetailRow label="Calibration status" value={model.calibration_status ?? "—"} />
      <DetailRow label="Last epoch" value={model.last_completed_epoch === null || model.last_completed_epoch === undefined ? "—" : String(model.last_completed_epoch)} />
      <DetailRow label="Global step" value={model.global_training_step === null || model.global_training_step === undefined ? "—" : String(model.global_training_step)} />
      <DetailRow label="Training timestamp" value={formatDateTime(model.training_timestamp)} />

      {model.validation_metrics && Object.keys(model.validation_metrics).length > 0 ? (
        <div className="space-y-1">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Validation metrics
          </p>
          <div className="grid grid-cols-2 gap-1.5">
            {Object.entries(model.validation_metrics).map(([key, value]) => (
              <div key={key} className="flex items-center justify-between rounded border border-border bg-surface-muted/30 px-2.5 py-1.5">
                <span className="text-[10px] text-muted-foreground">{humanizeEnum(key)}</span>
                <span className="font-mono tabular-nums text-foreground">{value.toFixed(4)}</span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {model.error ? (
        <p className="rounded-md border border-contradicted/40 bg-contradicted/5 p-2 text-contradicted">{model.error}</p>
      ) : null}

      {command ? (
        <div className="space-y-1">
          <p className="text-[10px] font-semibold uppercase tracking-wider text-muted-foreground">
            Manual training command
          </p>
          <pre className="overflow-x-auto rounded-md border border-border bg-surface-muted/40 p-2.5 font-mono text-[11px] text-foreground">
            {command}
          </pre>
        </div>
      ) : null}
    </div>
  );
}

function DetailRow({ label, value, mono }: { label: string; value: string; mono?: boolean }) {
  return (
    <div className="flex items-start justify-between gap-3">
      <span className="shrink-0 text-muted-foreground">{label}</span>
      <span className={`min-w-0 break-all text-right text-foreground ${mono ? "font-mono text-[11px]" : ""}`}>
        {value}
      </span>
    </div>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <span className="text-muted-foreground">{label}</span>
      <span className="truncate font-mono text-foreground">{value}</span>
    </div>
  );
}
