import * as React from "react";
import { useQuery } from "@tanstack/react-query";
import { Outlet, useLocation } from "react-router-dom";
import { Sidebar } from "./Sidebar";
import { Topbar } from "./Topbar";
import { CommandPalette } from "./CommandPalette";
import { useSettingsStore } from "@/store/settingsStore";
import { useHealth } from "@/hooks/useHealth";
import { useModelReadiness } from "@/hooks/useModels";
import { api } from "@/lib/api";
import { queryKeys } from "@/lib/queryClient";

/** Persistent application chrome: vinyl tracklist sidebar, red live ticker, and routed outlet. */
export function AppShell() {
  const [mobileNavOpen, setMobileNavOpen] = React.useState(false);
  const [commandOpen, setCommandOpen] = React.useState(false);
  const loadSettings = useSettingsStore((s) => s.load);
  const location = useLocation();
  const health = useHealth();
  const readiness = useModelReadiness();

  const history = useQuery({
    queryKey: queryKeys.history,
    queryFn: ({ signal }) => api.history(signal),
    staleTime: 30_000,
  });

  React.useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  React.useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setCommandOpen((open) => !open);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const online = health.isSuccess && !health.isError;
  const models = readiness.data ?? [];
  const readyCount = models.filter((m) => m.ready).length;
  const items = history.data?.items ?? [];
  const supported = items.filter((item) => item.overall_verdict === "SUPPORTED").length;
  const contradicted = items.filter((item) => item.overall_verdict === "CONTRADICTED").length;
  const insufficient = items.filter(
    (item) => item.overall_verdict === "INSUFFICIENT_EVIDENCE",
  ).length;

  const tickerText = [
    `${readyCount} OF ${models.length} MODELS READY`,
    `BACKEND ${health.isLoading ? "CONNECTING" : online ? "ONLINE" : "OFFLINE"}`,
    `${contradicted} CAPS CAUGHT`,
    `${insufficient} STILL SUS`,
    `${supported} FACTS SUPPORTED${supported === 0 ? " (FOR NOW)" : ""}`,
  ].join(" /// ");

  const isCommandCentre = location.pathname === "/";

  return (
    <div className="brutal-canvas flex h-screen w-full overflow-hidden">
      <Sidebar
        isOpen={mobileNavOpen}
        onClose={() => setMobileNavOpen(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col min-[820px]:pl-[250px]">
        {/* Top Live Signal Red Marquee Strip */}
        <div className="relative flex h-7 shrink-0 items-center overflow-hidden bg-sticker-red text-[#080808] border-b border-[#080808]">
          <div className="flex w-max animate-marquee whitespace-nowrap font-display text-[13px] uppercase tracking-[0.06em]">
            <span className="pr-8">
              {tickerText} {"///"} {tickerText} {"///"}
            </span>
            <span className="pr-8" aria-hidden="true">
              {tickerText} {"///"} {tickerText} {"///"}
            </span>
          </div>
        </div>

        {/* Mobile Top Bar (< 820px) on Command Centre so hamburger drawer is always reachable */}
        {isCommandCentre ? (
          <header className="flex items-center justify-between border-b-2 border-[#FF2E2E] bg-[#0B0B0B] px-4 py-2 text-white min-[820px]:hidden">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              aria-label="Open navigation menu"
              aria-expanded={mobileNavOpen}
              aria-controls="primary-sidebar"
              className="sidebar-focus-ring inline-flex h-[44px] w-[44px] items-center justify-center rounded-[10px] border-2 border-[#FF2E2E] bg-[#0B0B0B] text-white shadow-[3px_3px_0_#FF2E2E] active:translate-y-[2px] active:shadow-[1px_1px_0_#FF2E2E]"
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

            <span className="font-display text-[22px] uppercase tracking-tight text-white [text-shadow:2px_2px_0_#2F6BFF]">
              NO CAP <span className="text-[#FFE500]">AI</span>
            </span>

            <button
              type="button"
              onClick={() => setCommandOpen(true)}
              aria-label="Open command search"
              className="sidebar-focus-ring inline-flex h-[44px] items-center justify-center rounded-[10px] border-2 border-white/25 bg-[#0B0B0B] px-3 font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-white hover:border-[#FF2E2E]"
            >
              ⌘K
            </button>
          </header>
        ) : (
          <Topbar
            onOpenCommand={() => setCommandOpen(true)}
            onOpenMobileNav={() => setMobileNavOpen(true)}
            mobileNavOpen={mobileNavOpen}
          />
        )}

        <main className="flex-1 overflow-y-auto">
          <div className="mx-auto w-full max-w-[1600px] px-5 py-6 lg:px-10 lg:py-8">
            <Outlet />
          </div>
        </main>
      </div>

      <CommandPalette open={commandOpen} onOpenChange={setCommandOpen} />
    </div>
  );
}
