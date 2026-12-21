import { create } from "zustand";
import type { AnalysisResponse, BoundingBox, MaskOverlay, Verdict } from "@/types";

export type MediaKind = "image" | "video";

export interface UploadedMedia {
  fileId?: string;
  url?: string;
  name: string;
  mediaType: MediaKind;
}

export interface MediaLayerToggles {
  showBoxes: boolean;
  showMasks: boolean;
  maskOpacity: number;
  showLabels: boolean;
  compareOriginal: boolean;
}

interface AnalysisState {
  /** Backing media selected in a workspace (uploaded or remote URL). */
  media: UploadedMedia | null;
  /** Latest completed/streamed analysis for the active workspace. */
  result: AnalysisResponse | null;
  /** Currently highlighted claim (drives visual-evidence highlighting). */
  selectedClaimId: string | null;
  /** Currently highlighted evidence record. */
  selectedEvidenceId: string | null;
  /** Active background job id, when the backend returns a job rather than a result. */
  jobId: string | null;
  /** Layer visibility controls shared by the media canvases. */
  layers: MediaLayerToggles;
  /** Last error surfaced by a workspace action. */
  error: string | null;

  setMedia: (media: UploadedMedia | null) => void;
  setResult: (result: AnalysisResponse | null) => void;
  setJobId: (jobId: string | null) => void;
  setError: (error: string | null) => void;
  selectClaim: (claimId: string | null) => void;
  selectEvidence: (evidenceId: string | null) => void;
  setLayer: <K extends keyof MediaLayerToggles>(key: K, value: MediaLayerToggles[K]) => void;
  reset: () => void;
}

const initialLayers: MediaLayerToggles = {
  showBoxes: true,
  showMasks: true,
  maskOpacity: 0.45,
  showLabels: true,
  compareOriginal: false,
};

export const useAnalysisStore = create<AnalysisState>((set) => ({
  media: null,
  result: null,
  selectedClaimId: null,
  selectedEvidenceId: null,
  jobId: null,
  layers: initialLayers,
  error: null,

  setMedia: (media) => set({ media }),
  setResult: (result) => set({ result }),
  setJobId: (jobId) => set({ jobId }),
  setError: (error) => set({ error }),
  selectClaim: (selectedClaimId) => set({ selectedClaimId }),
  selectEvidence: (selectedEvidenceId) => set({ selectedEvidenceId }),
  setLayer: (key, value) => set((state) => ({ layers: { ...state.layers, [key]: value } })),
  reset: () =>
    set({
      media: null,
      result: null,
      selectedClaimId: null,
      selectedEvidenceId: null,
      jobId: null,
      error: null,
      layers: initialLayers,
    }),
}));

/* ---- Derived selectors -------------------------------------------------- */

/** Evidence bounding boxes / masks associated with a specific claim. */
export function claimVisualEvidence(
  result: AnalysisResponse | null,
  claimId: string | null,
): { boxes: BoundingBox[]; masks: MaskOverlay[] } {
  if (!result || !claimId) return { boxes: [], masks: [] };
  const claim = result.claims.find((c) => c.claim_id === claimId);
  const ids = new Set<string>([
    ...(claim?.supporting_evidence_ids ?? []),
    ...(claim?.contradicting_evidence_ids ?? []),
  ]);
  const records = result.evidence.filter(
    (e) => e.claim_id === claimId || ids.has(e.evidence_id),
  );
  const boxes: BoundingBox[] = [];
  const masks: MaskOverlay[] = [];
  for (const record of records) {
    if (record.bbox) boxes.push(record.bbox);
    if (record.mask) masks.push(record.mask);
  }
  return { boxes, masks };
}

/** Count claims by verdict for dashboard summaries. */
export function verdictCounts(result: AnalysisResponse | null): Record<Verdict, number> {
  const counts: Record<Verdict, number> = {
    SUPPORTED: 0,
    CONTRADICTED: 0,
    INSUFFICIENT_EVIDENCE: 0,
  };
  for (const claim of result?.claims ?? []) {
    if (claim.verdict) counts[claim.verdict] += 1;
  }
  return counts;
}
