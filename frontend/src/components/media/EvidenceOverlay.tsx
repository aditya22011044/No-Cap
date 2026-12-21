import { cn } from "@/lib/utils";
import type { BoundingBox, MaskOverlay } from "@/types";

/** A viewBox-space (0..100) bounding box plus the payload used for interaction. */
export interface OverlayBox extends BoundingBox {
  id?: string;
  tone?: "default" | "selected" | "support" | "contradict";
}

export interface EvidenceOverlayProps {
  boxes?: OverlayBox[];
  masks?: MaskOverlay[];
  showBoxes?: boolean;
  showMasks?: boolean;
  showLabels?: boolean;
  maskOpacity?: number;
  selectedId?: string | null;
  onSelectBox?: (id: string) => void;
  className?: string;
}

const TONE_STROKE: Record<NonNullable<OverlayBox["tone"]>, string> = {
  default: "hsl(var(--accent))",
  selected: "hsl(var(--foreground))",
  support: "hsl(var(--supported))",
  contradict: "hsl(var(--contradicted))",
};

/**
 * SVG/HTML evidence overlay. Boxes and masks are supplied in the image's own
 * coordinate space and rendered as a percentage-based layer so it stays aligned
 * under any responsive scaling of the parent (zoom/pan is handled by the canvas).
 */
export function EvidenceOverlay({
  boxes = [],
  masks = [],
  showBoxes = true,
  showMasks = true,
  showLabels = true,
  maskOpacity = 0.45,
  selectedId,
  onSelectBox,
  className,
}: EvidenceOverlayProps) {
  const hasContent = (showBoxes && boxes.length > 0) || (showMasks && masks.length > 0);
  if (!hasContent) return null;

  return (
    <div className={cn("pointer-events-none absolute inset-0", className)}>
      {showMasks && masks.length > 0 ? (
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 h-full w-full"
        >
          {masks.map((mask) =>
            mask.png_base64 ? (
              <image
                key={mask.mask_id}
                href={`data:image/png;base64,${mask.png_base64}`}
                x={0}
                y={0}
                width={100}
                height={100}
                opacity={maskOpacity}
                preserveAspectRatio="none"
              />
            ) : mask.points && mask.points.length > 1 ? (
              <polygon
                key={mask.mask_id}
                points={mask.points.map(([px, py]) => `${px * 100},${py * 100}`).join(" ")}
                fill="hsl(var(--accent))"
                fillOpacity={maskOpacity}
                stroke="hsl(var(--accent))"
                strokeWidth={0.4}
                vectorEffect="non-scaling-stroke"
              />
            ) : null,
          )}
        </svg>
      ) : null}

      {showBoxes && boxes.length > 0 ? (
        <svg
          viewBox="0 0 100 100"
          preserveAspectRatio="none"
          className="absolute inset-0 h-full w-full"
        >
          {boxes.map((box, i) => {
            const id = box.id ?? `box-${i}`;
            const selected = selectedId === id;
            const isContradict = box.tone === "contradict";
            return (
              <rect
                key={id}
                x={box.x * 100}
                y={box.y * 100}
                width={box.width * 100}
                height={box.height * 100}
                fill={
                  selected
                    ? "hsl(var(--foreground) / 0.08)"
                    : isContradict
                      ? "hsl(var(--contradicted) / 0.06)"
                      : "transparent"
                }
                stroke={TONE_STROKE[selected ? "selected" : box.tone ?? "default"]}
                strokeWidth={selected ? 1.5 : 1.0}
                strokeDasharray={isContradict ? "4 3" : undefined}
                vectorEffect="non-scaling-stroke"
              />
            );
          })}
        </svg>
      ) : null}

      {showBoxes && showLabels
        ? boxes.map((box, i) => {
            const id = box.id ?? `box-${i}`;
            return (
              <button
                key={`label-${id}`}
                type="button"
                onClick={() => onSelectBox?.(id)}
                style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%` }}
                className={cn(
                  "pointer-events-auto absolute -translate-y-full whitespace-nowrap rounded-sm border px-1.5 py-0.5 font-mono text-[10px] font-medium backdrop-blur-sm",
                  selectedId === id
                    ? "border-foreground/70 bg-foreground/95 text-background"
                    : box.tone === "contradict"
                      ? "border-contradicted/70 bg-contradicted/85 text-white"
                      : "border-border bg-black/80 text-white",
                )}
              >
                {box.label ?? "object"}
                {box.score !== null && box.score !== undefined ? ` · ${box.score.toFixed(2)}` : ""}
              </button>
            );
          })
        : null}
    </div>
  );
}
