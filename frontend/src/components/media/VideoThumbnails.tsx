import * as React from "react";
import { Film } from "lucide-react";
import { cn, formatTimestamp } from "@/lib/utils";
import { Button } from "@/components/ui/button";

export interface VideoThumbnailsProps {
  src?: string | null;
  count?: number;
  onSelect?: (seconds: number) => void;
  activeTime?: number | null;
  className?: string;
}

interface Frame {
  time: number;
  url: string;
}

function seek(video: HTMLVideoElement, time: number): Promise<void> {
  return new Promise((resolve) => {
    const onSeeked = () => {
      video.removeEventListener("seeked", onSeeked);
      resolve();
    };
    video.addEventListener("seeked", onSeeked);
    video.currentTime = time;
  });
}

/**
 * Client-side frame sampling: captures evenly-spaced thumbnails from the actual
 * uploaded video (no server round-trip). Selecting a thumbnail seeks the player.
 */
export function VideoThumbnails({
  src,
  count = 8,
  onSelect,
  activeTime,
  className,
}: VideoThumbnailsProps) {
  const videoRef = React.useRef<HTMLVideoElement | null>(null);
  const [frames, setFrames] = React.useState<Frame[]>([]);
  const [busy, setBusy] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  React.useEffect(() => {
    setFrames([]);
    setError(null);
  }, [src]);

  const generate = async () => {
    const video = videoRef.current;
    if (!video || !src) return;
    setBusy(true);
    setError(null);
    try {
      if (!Number.isFinite(video.duration) || video.duration === 0) {
        await new Promise<void>((resolve) =>
          video.addEventListener("loadedmetadata", () => resolve(), { once: true }),
        );
      }
      const duration = video.duration;
      if (!Number.isFinite(duration) || duration === 0) {
        setError("Unable to read video duration.");
        setBusy(false);
        return;
      }
      const canvas = document.createElement("canvas");
      const scale = Math.min(1, 320 / (video.videoWidth || 320));
      canvas.width = Math.max(1, Math.round((video.videoWidth || 320) * scale));
      canvas.height = Math.max(1, Math.round((video.videoHeight || 180) * scale));
      const ctx = canvas.getContext("2d");
      const captured: Frame[] = [];
      for (let i = 0; i < count; i += 1) {
        const time = (duration * (i + 0.5)) / count;
        // eslint-disable-next-line no-await-in-loop
        await seek(video, time);
        if (ctx) {
          ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
          captured.push({ time, url: canvas.toDataURL("image/jpeg", 0.7) });
        }
      }
      setFrames(captured);
    } catch {
      setError("Frame sampling failed in the browser.");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className={cn("space-y-2", className)}>
      <video ref={videoRef} src={src ?? undefined} className="hidden" muted playsInline preload="metadata" />

      <div className="flex items-center justify-between">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
          Frame Thumbnails
        </span>
        <Button variant="outline" size="sm" onClick={generate} disabled={!src || busy} loading={busy}>
          <Film className="h-3.5 w-3.5" /> Sample {count}
        </Button>
      </div>

      {error ? <p className="text-[11px] text-contradicted">{error}</p> : null}

      {frames.length === 0 && !busy ? (
        <p className="rounded-md border border-dashed border-border/70 p-3 text-[11px] text-muted-foreground">
          Sample frames from the video to preview its temporal coverage. Thumbnails are captured
          locally from the uploaded file.
        </p>
      ) : (
        <div className="grid grid-cols-4 gap-2">
          {frames.map((frame) => {
            const active =
              activeTime !== null &&
              activeTime !== undefined &&
              Math.abs(activeTime - frame.time) < 0.75;
            return (
              <button
                key={frame.time}
                type="button"
                onClick={() => onSelect?.(frame.time)}
                className={cn(
                  "group relative overflow-hidden rounded-md border",
                  active ? "border-accent" : "border-border hover:border-accent/60",
                )}
                title={formatTimestamp(frame.time)}
              >
                <img src={frame.url} alt={formatTimestamp(frame.time)} className="aspect-video w-full object-cover" />
                <span className="absolute bottom-1 left-1 rounded bg-black/70 px-1 py-0.5 font-mono text-[9px] text-white">
                  {formatTimestamp(frame.time)}
                </span>
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
