import * as React from "react";
import { useNavigate } from "react-router-dom";
import { Search } from "lucide-react";
import { cn } from "@/lib/utils";
import { Dialog, DialogContent } from "@/components/ui/dialog";
import { ALL_NAV_ITEMS } from "./nav";

export interface CommandPaletteProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
}

/** ⌘K navigation palette over the application routes. */
export function CommandPalette({ open, onOpenChange }: CommandPaletteProps) {
  const navigate = useNavigate();
  const [query, setQuery] = React.useState("");
  const [activeIndex, setActiveIndex] = React.useState(0);

  const results = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return ALL_NAV_ITEMS;
    return ALL_NAV_ITEMS.filter(
      (item) =>
        item.label.toLowerCase().includes(q) ||
        item.description.toLowerCase().includes(q) ||
        item.track.includes(q),
    );
  }, [query]);

  React.useEffect(() => {
    if (open) {
      setQuery("");
      setActiveIndex(0);
    }
  }, [open]);

  React.useEffect(() => setActiveIndex(0), [query]);

  const select = (index: number) => {
    const item = results[index];
    if (!item) return;
    navigate(item.path);
    onOpenChange(false);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActiveIndex((i) => Math.min(results.length - 1, i + 1));
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActiveIndex((i) => Math.max(0, i - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      select(activeIndex);
    }
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-xl p-0">
        <div className="flex items-center gap-2 border-b-2 border-border px-3.5 py-3">
          <Search className="h-4 w-4 text-primary" />
          <input
            autoFocus
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder="JUMP TO TRACK OR MODULE…"
            className="flex-1 bg-transparent font-mono text-xs uppercase tracking-wider text-foreground outline-none placeholder:text-muted-foreground"
          />
          <kbd className="border border-border bg-surface-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
            ESC
          </kbd>
        </div>

        <div className="max-h-80 overflow-y-auto p-1.5">
          {results.length === 0 ? (
            <p className="px-3 py-6 text-center font-mono text-xs uppercase text-muted-foreground">
              No matching tracks.
            </p>
          ) : (
            results.map((item, index) => {
              const Icon = item.icon;
              return (
                <button
                  key={item.path}
                  type="button"
                  onMouseEnter={() => setActiveIndex(index)}
                  onClick={() => select(index)}
                  className={cn(
                    "flex w-full items-center gap-3 px-3 py-2 text-left transition-colors",
                    index === activeIndex
                      ? "border border-sticker-red bg-sticker-red/15"
                      : "border border-transparent hover:bg-surface-muted",
                  )}
                >
                  <span className="font-mono text-[11px] font-bold text-primary">
                    {item.track}
                  </span>
                  <Icon className="h-4 w-4 shrink-0 text-foreground" />
                  <span className="min-w-0 flex-1">
                    <span className="block truncate font-display text-sm uppercase tracking-wider text-foreground">
                      {item.label}
                    </span>
                    <span className="block truncate text-xs text-muted-foreground">
                      {item.description}
                    </span>
                  </span>
                </button>
              );
            })
          )}
        </div>
      </DialogContent>
    </Dialog>
  );
}
