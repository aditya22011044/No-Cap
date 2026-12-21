import * as React from "react";
import { Network } from "lucide-react";
import { cn } from "@/lib/utils";
import { EmptyState } from "@/components/common/EmptyState";
import type { AnalysisResponse } from "@/types";

export interface EvidenceGraphProps {
  analysis: AnalysisResponse | null;
  selectedClaimId?: string | null;
  onSelectClaim?: (claimId: string) => void;
  onSelectEvidence?: (evidenceId: string) => void;
  className?: string;
}

interface GraphNode {
  id: string;
  label: string;
  kind: "claim" | "evidence";
  y: number;
  color: string;
}

/**
 * A compact, deterministic node-link view of the evidence graph: claims on the
 * left, their supporting/contradicting evidence on the right. This is a direct
 * rendering of the returned records — no edges are invented.
 */
export function EvidenceGraph({
  analysis,
  selectedClaimId,
  onSelectClaim,
  onSelectEvidence,
  className,
}: EvidenceGraphProps) {
  const nodes = React.useMemo(() => {
    if (!analysis) return { nodes: [] as GraphNode[], edges: [] as Array<{ from: string; to: string; color: string }> };
    const evidenceIds = new Set(analysis.evidence.map((e) => e.evidence_id));
    const claimNodes: GraphNode[] = analysis.claims.map((claim, i) => ({
      id: `claim:${claim.claim_id}`,
      label: claim.text.length > 34 ? `${claim.text.slice(0, 33)}…` : claim.text,
      kind: "claim",
      y: 40 + i * 46,
      color: claim.verdict ? `hsl(var(--${
        claim.verdict === "SUPPORTED" ? "supported" : claim.verdict === "CONTRADICTED" ? "contradicted" : "insufficient"
      }))` : "hsl(var(--unavailable))",
    }));
    const evidenceNodes: GraphNode[] = analysis.evidence.map((record, i) => ({
      id: `evidence:${record.evidence_id}`,
      label: (record.label ?? record.type).replace(/_/g, " "),
      kind: "evidence",
      y: 40 + i * 40,
      color: "hsl(var(--accent))",
    }));

    const edges: Array<{ from: string; to: string; color: string }> = [];
    for (const claim of analysis.claims) {
      for (const id of claim.supporting_evidence_ids ?? []) {
        if (evidenceIds.has(id)) {
          edges.push({
            from: `claim:${claim.claim_id}`,
            to: `evidence:${id}`,
            color: `hsl(var(--supported))`,
          });
        }
      }
      for (const id of claim.contradicting_evidence_ids ?? []) {
        if (evidenceIds.has(id))
          edges.push({
            from: `claim:${claim.claim_id}`,
            to: `evidence:${id}`,
            color: `hsl(var(--contradicted))`,
          });
      }
    }
    return { nodes: [...claimNodes, ...evidenceNodes], edges };
  }, [analysis]);

  if (!analysis || (analysis.claims.length === 0 && analysis.evidence.length === 0)) {
    return (
      <EmptyState
        icon={Network}
        title="No evidence graph"
        description="Run a verification analysis to build the claim–evidence graph."
        className={className}
      />
    );
  }

  const claimCount = analysis.claims.length;
  const evidenceCount = analysis.evidence.length;
  const height = Math.max(claimCount * 46, evidenceCount * 40, 160) + 40;
  const nodeById = new Map(nodes.nodes.map((n) => [n.id, n]));

  return (
    <div className={cn("overflow-x-auto rounded-lg border border-border bg-surface-muted/20 p-3", className)}>
      <svg width="100%" viewBox={`0 0 520 ${height}`} style={{ minWidth: 480, height }}>
        {nodes.edges.map((edge, i) => {
          const from = nodeById.get(edge.from);
          const to = nodeById.get(edge.to);
          if (!from || !to) return null;
          const dim = selectedClaimId && !edge.from.endsWith(selectedClaimId);
          return (
            <path
              key={i}
              d={`M 170 ${from.y} C 260 ${from.y}, 260 ${to.y}, 350 ${to.y}`}
              fill="none"
              stroke={edge.color}
              strokeWidth={1.2}
              opacity={dim ? 0.12 : 0.7}
            />
          );
        })}

        {nodes.nodes.map((node) => {
          const isClaim = node.kind === "claim";
          const selected = isClaim && selectedClaimId && node.id.endsWith(selectedClaimId);
          return (
            <g
              key={node.id}
              transform={`translate(${isClaim ? 8 : 350}, ${node.y - 13})`}
              className="cursor-pointer"
              onClick={() => {
                if (isClaim) onSelectClaim?.(node.id.replace("claim:", ""));
                else onSelectEvidence?.(node.id.replace("evidence:", ""));
              }}
            >
              <rect
                width={162}
                height={26}
                rx={5}
                className="fill-surface"
                stroke={selected ? "hsl(var(--accent))" : "hsl(var(--border))"}
                strokeWidth={selected ? 1.6 : 1}
              />
              {isClaim ? <rect width={3} height={26} rx={1.5} fill={node.color} /> : null}
              <circle cx={isClaim ? 12 : 150} cy={13} r={3.5} fill={node.color} />
              <text
                x={isClaim ? 24 : 12}
                y={17}
                fontSize={9.5}
                className="fill-foreground"
                style={{ fontFamily: "'JetBrains Mono', monospace" }}
              >
                {node.label}
              </text>
            </g>
          );
        })}

        <text x={8} y={22} fontSize={9.5} className="fill-muted-foreground" style={{ fontFamily: "'JetBrains Mono', monospace", fontWeight: 600, letterSpacing: 1.4 }}>
          CLAIMS
        </text>
        <text x={350} y={22} fontSize={9.5} className="fill-muted-foreground" style={{ fontFamily: "'JetBrains Mono', monospace", fontWeight: 600, letterSpacing: 1.4 }}>
          EVIDENCE
        </text>
      </svg>

      <div className="mt-2 flex flex-wrap items-center gap-3 text-[10px] text-muted-foreground">
        <span className="flex items-center gap-1">
          <span className="h-2 w-4 rounded-sm" style={{ background: "hsl(var(--supported))" }} /> supports
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-4 rounded-sm" style={{ background: "hsl(var(--contradicted))" }} /> contradicts
        </span>
        <span className="flex items-center gap-1">
          <span className="h-2 w-4 rounded-sm" style={{ background: "hsl(var(--unavailable))" }} /> not evaluated
        </span>
      </div>
    </div>
  );
}
