import { Link, useLocation } from "react-router-dom";
import { Command, Moon, Settings, Sun } from "lucide-react";
import { cn } from "@/lib/utils";
import { Button, buttonVariants } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tooltip } from "@/components/ui/tooltip";
import { useThemeStore } from "@/store/themeStore";
import { useHealth } from "@/hooks/useHealth";
import { ALL_NAV_ITEMS } from "./nav";

export interface TopbarProps {
  onOpenCommand: () => void;
  onOpenMobileNav?: () => void;
  mobileNavOpen?: boolean;
}

function useCurrentTitle(): { title: string; description: string; code: string } {
  const location = useLocation();
  const match = ALL_NAV_ITEMS.find((item) =>
    item.path === "/" ? location.pathname === "/" : location.pathname.startsWith(item.path),
  );
  const track = match?.track ?? "00";
  return {
    title: match?.label ?? "NO CAP.AI",
    description: match?.description ?? "",
    code: `TRACK ${track}`,
  };
}

export function Topbar({
  onOpenCommand,
  onOpenMobileNav,
  mobileNavOpen = false,
}: TopbarProps) {
  const { title, description, code } = useCurrentTitle();
  const { theme, toggleTheme } = useThemeStore();
  const health = useHealth();

  const online = health.isSuccess && !health.isError;
  const statusLabel = health.isLoading
    ? "CONNECTING..."
    : online
      ? "BACKEND ONLINE"
      : "BACKEND OFFLINE";

  return (
    <header className="flex min-h-[56px] shrink-0 items-center justify-between gap-4 border-b border-border bg-surface px-4 py-2.5 lg:px-6">
      <div className="flex min-w-0 items-center gap-3">
        {onOpenMobileNav ? (
          <button
            type="button"
            onClick={onOpenMobileNav}
            aria-label="Open navigation menu"
            aria-expanded={mobileNavOpen}
            aria-controls="primary-sidebar"
            className="sidebar-focus-ring inline-flex h-[44px] w-[44px] shrink-0 items-center justify-center rounded-[10px] border-2 border-[#FF2E2E] bg-[#0B0B0B] text-white shadow-[3px_3px_0_#FF2E2E] active:translate-y-[2px] active:shadow-[1px_1px_0_#FF2E2E] min-[820px]:hidden"
          >
            <svg
              width="20"
              height="20"
              viewBox="0 0 20 20"
              fill="none"
              xmlns="http://www.w3.org/2000/svg"
              aria-hidden="true"
            >
              <path
                d="M3 5H17M3 10H17M3 15H17"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="square"
              />
            </svg>
          </button>
        ) : null}
        <span className="hidden shrink-0 border border-sticker-red bg-sticker-red/10 px-2 py-0.5 font-mono text-[10px] font-bold uppercase tracking-[0.14em] text-sticker-red md:inline-flex">
          {code}
        </span>
        <div className="min-w-0">
          <h1 className="truncate font-display text-lg uppercase leading-none tracking-wide text-foreground">
            {title}
          </h1>
          {description ? (
            <p className="mt-0.5 truncate text-[11px] text-muted-foreground">{description}</p>
          ) : null}
        </div>
      </div>

      <div className="flex items-center gap-2">
        <Tooltip
          content={
            online
              ? `Backend online · v${health.data?.version ?? "—"}`
              : "The frontend cannot reach the backend. Check the base URL in Settings."
          }
        >
          <Badge variant={online ? "supported" : "contradicted"} className="gap-1.5">
            <span className="relative flex h-2 w-2">
              <span
                className={cn(
                  "inline-flex h-2 w-2",
                  online ? "bg-supported" : "bg-contradicted",
                )}
              />
            </span>
            <span>{statusLabel}</span>
          </Badge>
        </Tooltip>

        <Button
          variant="ghost"
          size="sm"
          onClick={onOpenCommand}
          className="gap-2 border border-border text-muted-foreground"
        >
          <Command className="h-3.5 w-3.5" />
          <span className="hidden sm:inline">Search</span>
          <kbd className="ml-1 hidden border border-border bg-background px-1.5 py-0.5 font-mono text-[10px] sm:inline">
            ⌘K
          </kbd>
        </Button>

        <Tooltip content={theme === "dark" ? "Switch to Zine Paper (light)" : "Switch to No-Cap Black (dark)"}>
          <Button variant="ghost" size="icon" className="border border-border" onClick={toggleTheme} aria-label="Toggle theme">
            {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
          </Button>
        </Tooltip>

        <Tooltip content="Settings">
          <Link
            to="/settings"
            aria-label="Settings"
            className={cn(buttonVariants({ variant: "ghost", size: "icon" }), "border border-border text-muted-foreground")}
          >
            <Settings className="h-4 w-4" />
          </Link>
        </Tooltip>
      </div>
    </header>
  );
}
