import * as React from "react";
import { ImageOff, Maximize2, Minus, Plus, RotateCcw } from "lucide-react";
import { cn } from "@/lib/utils";
import { Slider } from "@/components/ui/slider";
import { Button } from "@/components/ui/button";
import { EvidenceOverlay, type OverlayBox } from "./EvidenceOverlay";
import type { BoundingBox, MaskOverlay } from "@/types";

export interface ImageCanvasProps {
  src?: string | null;
  boxes?: BoundingBox[];
  masks?: MaskOverlay[];
  showBoxes?: boolean;
  showMasks?: boolean;
  showLabels?: boolean;
  maskOpacity?: number;
  onMaskOpacityChange?: (value: number) => void;
  selectedId?: string | null;
  onSelectBox?: (id: string) => void;
  /** Optional original image shown for side-by-side comparison. */
  compareSrc?: string | null;
  className?: string;
  emptyLabel?: string;
}

interface Size {
  width: number;
  height: number;
}

function normaliseBox(box: BoundingBox, size: Size): OverlayBox {
  const alreadyNormalised =
    box.coordinate_space === "normalized" ||
    (!box.coordinate_space && box.x <= 1 && box.y <= 1 && box.width <= 1 && box.height <= 1);
  const divisorX = alreadyNormalised ? 1 : size.width;
  const divisorY = alreadyNormalised ? 1 : size.height;
  return {
    ...box,
    x: divisorX ? box.x / divisorX : box.x,
    y: divisorY ? box.y / divisorY : box.y,
    width: divisorX ? box.width / divisorX : box.width,
    height: divisorY ? box.height / divisorY : box.height,
  };
}

function normaliseMask(mask: MaskOverlay, size: Size): MaskOverlay {
  if (!mask.points || size.width === 0) return mask;
  const points = mask.points.map(([px, py]) => {
    const normalised = px <= 1 && py <= 1;
    return [normalised ? px : px / size.width, normalised ? py : py / size.height] as [number, number];
  });
  return { ...mask, points };
}

/**
 * Image viewer with bounding-box / mask overlays, zoom, pan and a mask-opacity
 * control. Overlays are only drawn for records actually returned by the backend.
 */
export function ImageCanvas({
  src,
  boxes = [],
  masks = [],
  showBoxes = true,
  showMasks = true,
  showLabels = true,
  maskOpacity = 0.45,
  onMaskOpacityChange,
  selectedId,
  onSelectBox,
  compareSrc,
  className,
  emptyLabel = "No media loaded",
}: ImageCanvasProps) {
  const [size, setSize] = React.useState<Size>({ width: 0, height: 0 });
  const [scale, setScale] = React.useState(1);
  const [offset, setOffset] = React.useState({ x: 0, y: 0 });
  const dragRef = React.useRef<{ x: number; y: number; ox: number; oy: number } | null>(null);

  const reset = React.useCallback(() => {
    setScale(1);
    setOffset({ x: 0, y: 0 });
  }, []);

  React.useEffect(() => {
    reset();
  }, [src, reset]);

  const onWheel = (e: React.WheelEvent) => {
    const next = Math.min(6, Math.max(1, scale - e.deltaY * 0.0015));
    setScale(Number(next.toFixed(3)));
  };

  const onPointerDown = (e: React.PointerEvent) => {
    if (scale <= 1) return;
    (e.target as HTMLElement).setPointerCapture?.(e.pointerId);
    dragRef.current = { x: e.clientX, y: e.clientY, ox: offset.x, oy: offset.y };
  };
  const onPointerMove = (e: React.PointerEvent) => {
    if (!dragRef.current) return;
    setOffset({
      x: dragRef.current.ox + (e.clientX - dragRef.current.x),
      y: dragRef.current.oy + (e.clientY - dragRef.current.y),
    });
  };
  const onPointerUp = () => {
    dragRef.current = null;
  };

  const overlayBoxes = React.useMemo(
    () => boxes.map((b, i) => ({ ...normaliseBox(b, size), id: `box-${i}` })),
    [boxes, size],
  );
  const overlayMasks = React.useMemo(
    () => masks.map((m) => normaliseMask(m, size)),
    [masks, size],
  );

  if (!src) {
    return (
      <div
        className={cn(
          "flex min-h-[280px] flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border/70 bg-surface-muted/30 text-center",
          className,
        )}
      >
        <ImageOff className="h-6 w-6 text-muted-foreground" />
        <p className="text-xs text-muted-foreground">{emptyLabel}</p>
      </div>
    );
  }

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div
        className="viewfinder-frame relative flex-1 overflow-hidden rounded border border-border bg-black/65 grid-overlay"
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerLeave={onPointerUp}
        onDoubleClick={reset}
        style={{ cursor: scale > 1 ? (dragRef.current ? "grabbing" : "grab") : "default" }}
      >
        <div className={cn("flex h-full w-full items-center justify-center", compareSrc && "gap-2 p-2")}>
          <div className="relative inline-block">
            <img
              src={src}
              alt="Analysis media"
              draggable={false}
              onLoad={(e) =>
                setSize({
                  width: e.currentTarget.naturalWidth,
                  height: e.currentTarget.naturalHeight,
                })
              }
              className="block max-h-[62vh] w-auto max-w-full select-none object-contain transition-transform"
              style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
            />
            <div
              className="absolute inset-0 origin-center transition-transform"
              style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
            >
              <EvidenceOverlay
                boxes={overlayBoxes}
                masks={overlayMasks}
                showBoxes={showBoxes}
                showMasks={showMasks}
                showLabels={showLabels}
                maskOpacity={maskOpacity}
                selectedId={selectedId}
                onSelectBox={onSelectBox}
              />
            </div>
          </div>

          {compareSrc ? (
            <div className="relative inline-block">
              <img
                src={compareSrc}
                alt="Original reference"
                draggable={false}
                className="block max-h-[62vh] w-auto max-w-full select-none object-contain opacity-95"
              />
              <span className="absolute left-2 top-2 rounded border border-border bg-black/70 px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-white">
                Original
              </span>
            </div>
          ) : null}
        </div>
      </div>

      <div className="flex items-center gap-3 rounded-md border border-border bg-surface-muted/40 px-2.5 py-1.5">
        <div className="flex items-center gap-1">
          <Button variant="ghost" size="icon-sm" onClick={() => setScale((s) => Math.max(1, s - 0.25))} aria-label="Zoom out">
            <Minus />
          </Button>
          <span className="w-12 text-center font-mono text-[11px] tabular-nums text-muted-foreground">
            {Math.round(scale * 100)}%
          </span>
          <Button variant="ghost" size="icon-sm" onClick={() => setScale((s) => Math.min(6, s + 0.25))} aria-label="Zoom in">
            <Plus />
          </Button>
          <Button variant="ghost" size="icon-sm" onClick={reset} aria-label="Reset view">
            <RotateCcw />
          </Button>
        </div>
        <span className="h-4 w-px bg-border" />
        <div className="flex flex-1 items-center gap-2">
          <span className="text-[11px] text-muted-foreground">Mask opacity</span>
          <Slider
            value={maskOpacity}
            min={0}
            max={1}
            step={0.05}
            onValueChange={(v) => onMaskOpacityChange?.(v)}
            className="max-w-[160px]"
          />
          <span className="w-9 text-right font-mono text-[11px] tabular-nums text-muted-foreground">
            {Math.round(maskOpacity * 100)}%
          </span>
        </div>
        <Maximize2 className="h-3.5 w-3.5 text-muted-foreground" />
      </div>
    </div>
  );
}
