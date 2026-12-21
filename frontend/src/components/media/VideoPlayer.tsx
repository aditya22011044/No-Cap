import * as React from "react";
import { Pause, Play, Video } from "lucide-react";
import { cn, formatTimestamp } from "@/lib/utils";
import { Button } from "@/components/ui/button";

export interface VideoPlayerProps {
  src?: string | null;
  /** When this value changes the player seeks to that timestamp (seconds). */
  seekTo?: number | null;
  poster?: string | null;
  markers?: Array<{ at: number; label?: string }>;
  onTimeUpdate?: (time: number) => void;
  onDurationChange?: (duration: number) => void;
  className?: string;
  emptyLabel?: string;
}

/** Minimal, dependency-free video player with timestamp seeking + markers. */
export function VideoPlayer({
  src,
  seekTo,
  poster,
  markers = [],
  onTimeUpdate,
  onDurationChange,
  className,
  emptyLabel = "No video loaded",
}: VideoPlayerProps) {
  const videoRef = React.useRef<HTMLVideoElement | null>(null);
  const [playing, setPlaying] = React.useState(false);
  const [current, setCurrent] = React.useState(0);
  const [duration, setDuration] = React.useState(0);

  React.useEffect(() => {
    if (seekTo === null || seekTo === undefined) return;
    const video = videoRef.current;
    if (!video) return;
    video.currentTime = seekTo;
    void video.play().catch(() => undefined);
  }, [seekTo]);

  const toggle = () => {
    const video = videoRef.current;
    if (!video) return;
    if (video.paused) void video.play().catch(() => undefined);
    else video.pause();
  };

  const scrub = (e: React.ChangeEvent<HTMLInputElement>) => {
    const video = videoRef.current;
    if (!video) return;
    const time = Number(e.target.value);
    video.currentTime = time;
    setCurrent(time);
  };

  if (!src) {
    return (
      <div
        className={cn(
          "flex min-h-[240px] flex-col items-center justify-center gap-2 rounded-lg border border-dashed border-border/70 bg-surface-muted/30 text-center",
          className,
        )}
      >
        <Video className="h-6 w-6 text-muted-foreground" />
        <p className="text-xs text-muted-foreground">{emptyLabel}</p>
      </div>
    );
  }

  return (
    <div className={cn("flex flex-col gap-2", className)}>
      <div className="viewfinder-frame relative overflow-hidden rounded border border-border bg-black/75">
        <video
          ref={videoRef}
          src={src}
          poster={poster ?? undefined}
          className="max-h-[58vh] w-full bg-black"
          onPlay={() => setPlaying(true)}
          onPause={() => setPlaying(false)}
          onEnded={() => setPlaying(false)}
          onTimeUpdate={(e) => {
            const t = e.currentTarget.currentTime;
            setCurrent(t);
            onTimeUpdate?.(t);
          }}
          onLoadedMetadata={(e) => {
            const d = e.currentTarget.duration || 0;
            setDuration(d);
            onDurationChange?.(d);
          }}
        />
      </div>

      <div className="flex items-center gap-3 rounded-md border border-border bg-surface-muted/40 px-2.5 py-1.5">
        <Button variant="ghost" size="icon-sm" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>
          {playing ? <Pause /> : <Play />}
        </Button>
        <span className="font-mono text-[11px] tabular-nums text-muted-foreground">
          {formatTimestamp(current)} / {formatTimestamp(duration)}
        </span>
        <div className="relative flex-1">
          <input
            type="range"
            min={0}
            max={duration || 0}
            step={0.05}
            value={current}
            onChange={scrub}
            className="h-1.5 w-full cursor-pointer appearance-none rounded-full bg-border outline-none [&::-webkit-slider-thumb]:h-3.5 [&::-webkit-slider-thumb]:w-3.5 [&::-webkit-slider-thumb]:appearance-none [&::-webkit-slider-thumb]:rounded-full [&::-webkit-slider-thumb]:bg-primary"
          />
          {duration > 0
            ? markers.map((m, i) => (
                <span
                  key={`${m.at}-${i}`}
                  title={m.label ?? formatTimestamp(m.at)}
                  className="absolute top-1/2 h-2.5 w-1 -translate-y-1/2 rounded-sm bg-accent"
                  style={{ left: `${(m.at / duration) * 100}%` }}
                />
              ))
            : null}
        </div>
      </div>
    </div>
  );
}
