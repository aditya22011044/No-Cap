import * as React from "react";
import { Link, NavLink, useLocation } from "react-router-dom";
import { MotionConfig, motion, useReducedMotion } from "framer-motion";
import { cn } from "@/lib/utils";
import { useHealth } from "@/hooks/useHealth";
import { Logo } from "./Logo";
import { SIDEBAR_NAV_ITEMS, type SidebarNavItem } from "./nav";

export interface SidebarProps {
  /** Controls off-canvas drawer visibility below 820px viewport width. */
  isOpen?: boolean;
  /** Called when Escape is pressed, the scrim is tapped, or a route link is selected on mobile. */
  onClose?: () => void;
  /** Optional nav config override (defaults to SIDEBAR_NAV_ITEMS). */
  items?: SidebarNavItem[];
  /** Optional explicit backend status override (defaults to live /api/health query). */
  backendOnline?: boolean;
  className?: string;
}

const GROUP_ORDER: Array<SidebarNavItem["group"]> = [
  "SIDE A / TRACKLIST",
  "SIDE B / THE LAB",
];

function groupItems(items: SidebarNavItem[]) {
  const map = new Map<SidebarNavItem["group"], SidebarNavItem[]>();
  for (const group of GROUP_ORDER) {
    map.set(group, []);
  }
  for (const item of items) {
    const list = map.get(item.group) ?? [];
    list.push(item);
    map.set(item.group, list);
  }
  return Array.from(map.entries()).filter(([, list]) => list.length > 0);
}

/**
 * Reusable neo-brutalist mixtape left sidebar for No-Cap AI.
 * Fixed 250px rail on viewports >= 820px; off-canvas drawer with scrim below 820px.
 */
export function Sidebar({
  isOpen = false,
  onClose,
  items = SIDEBAR_NAV_ITEMS,
  backendOnline,
  className,
}: SidebarProps) {
  const location = useLocation();
  const health = useHealth();
  const prefersReducedMotion = useReducedMotion();

  const online =
    typeof backendOnline === "boolean"
      ? backendOnline
      : health.isSuccess && !health.isError;

  const grouped = React.useMemo(() => groupItems(items), [items]);

  // Close drawer on Escape key when open on mobile
  React.useEffect(() => {
    if (!isOpen || !onClose) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, onClose]);

  let staggerIndex = 0;

  return (
    <MotionConfig reducedMotion="user">
      {/* Dark scrim behind off-canvas drawer (< 820px) */}
      <div
        aria-hidden="true"
        onClick={onClose}
        className={cn(
          "fixed inset-0 z-40 bg-black/75 sidebar-scrim-transition min-[820px]:hidden",
          isOpen
            ? "pointer-events-auto opacity-100"
            : "pointer-events-none opacity-0",
        )}
      />

      <aside
        id="primary-sidebar"
        aria-label="Sidebar"
        className={cn(
          "fixed inset-y-0 left-0 z-50 flex h-dvh w-[250px] flex-col gap-[4px] overflow-y-auto no-scrollbar border-r-4 border-[#FF2E2E] bg-[#0B0B0B] px-[18px] py-[24px] text-white",
          "sidebar-drawer-transition min-[820px]:z-40 min-[820px]:translate-x-0",
          isOpen ? "translate-x-0" : "-translate-x-full",
          className,
        )}
      >
        {/* Logo Block (clickable, links to Command Centre) */}
        <div className="sidebar-logo-drop shrink-0">
          <Link
            to="/"
            onClick={onClose}
            aria-label="No-Cap AI Command Centre"
            className="sidebar-logo-link sidebar-focus-ring flex items-center gap-[12px] border-b-4 border-[#FF2E2E] pb-[18px] rounded-[4px]"
          >
            <Logo />

            <div className="min-w-0 flex flex-col">
              <span className="font-display text-[40px] leading-[0.86] uppercase tracking-tight text-white [text-shadow:3px_3px_0_#2F6BFF] whitespace-nowrap">
                NO CAP
              </span>
              <div className="mt-[4px] flex items-center gap-[8px]">
                <span className="inline-flex items-center justify-center bg-[#FFE500] px-[7px] py-[2px] font-display text-[22px] leading-none text-[#0B0B0B] -rotate-[3deg] shadow-[3px_3px_0_#FF2E2E] select-none">
                  AI
                </span>
                <span className="font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-white/90 whitespace-nowrap">
                  EST. 2026
                </span>
              </div>
            </div>
          </Link>

          <p className="mt-[12px] mb-[12px] font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-white/85">
            TRUTH BEYOND GENERATION
          </p>
        </div>

        {/* Mixtape Tracklist Navigation */}
        <nav aria-label="Primary" className="flex flex-1 flex-col gap-[16px]">
          {grouped.map(([groupLabel, groupList]) => (
            <div key={groupLabel} className="flex flex-col gap-[4px]">
              <p className="sidebar-group-label cursor-default select-none pl-[10px] py-[2px] font-mono text-[11px] font-semibold uppercase tracking-[0.14em] text-white/60">
                {groupLabel}
              </p>

              <ul className="flex flex-col gap-[4px]">
                {groupList.map((item) => {
                  const currentIndex = staggerIndex++;
                  const isRouteActive =
                    item.href === "/"
                      ? location.pathname === "/"
                      : location.pathname.startsWith(item.href);

                  return (
                    <motion.li
                      key={item.href}
                      initial={
                        prefersReducedMotion ? false : { opacity: 0, x: -16 }
                      }
                      animate={{ opacity: 1, x: 0 }}
                      transition={
                        prefersReducedMotion
                          ? { duration: 0 }
                          : {
                              duration: 0.35,
                              delay: currentIndex * 0.06,
                              ease: [0.22, 1, 0.36, 1],
                            }
                      }
                    >
                      <NavLink
                        to={item.href}
                        end={item.href === "/"}
                        onClick={onClose}
                        aria-current={isRouteActive ? "page" : undefined}
                        className={({ isActive }) =>
                          cn(
                            "sidebar-focus-ring sidebar-nav-item group relative flex min-h-[44px] items-center gap-[12px] rounded-[10px] border-2 p-[10px] font-grotesk text-[15px] font-bold leading-[1.2] text-white",
                            isActive
                              ? "sidebar-nav-item-active border-transparent bg-[#0B0B0B]"
                              : "border-transparent hover:border-[#FF2E2E]",
                          )
                        }
                      >
                        {({ isActive }) => (
                          <>
                            {isActive ? (
                              <motion.span
                                layoutId="sidebar-active-indicator"
                                aria-hidden="true"
                                transition={
                                  prefersReducedMotion
                                    ? { duration: 0 }
                                    : {
                                        type: "spring",
                                        stiffness: 420,
                                        damping: 34,
                                      }
                                }
                                className="pointer-events-none absolute -inset-[2px] z-0 rounded-[10px] border-2 border-[#FF2E2E] bg-[#0B0B0B] shadow-[4px_4px_0_#FF2E2E] group-active:shadow-[2px_2px_0_#FF2E2E]"
                              />
                            ) : null}

                            <span
                              className={cn(
                                "relative z-10 shrink-0 font-mono text-[11px] font-semibold tabular-nums tracking-[0.14em] transition-opacity duration-150",
                                isActive
                                  ? "text-white opacity-100"
                                  : "text-white/60 group-hover:text-white group-hover:opacity-100",
                              )}
                            >
                              {item.number}
                            </span>

                            <span className="relative z-10 flex-1 text-white">
                              {item.label}
                            </span>

                            {isActive ? (
                              <span
                                aria-hidden="true"
                                className="sidebar-active-dot relative z-10 ml-auto h-[8px] w-[8px] shrink-0 rounded-full bg-[#FF2E2E]"
                              />
                            ) : null}
                          </>
                        )}
                      </NavLink>
                    </motion.li>
                  );
                })}
              </ul>
            </div>
          ))}
        </nav>

        {/* Bottom Live Backend Status Pill */}
        <div className="mt-auto shrink-0 pt-[16px]">
          <div
            role="status"
            aria-live="polite"
            title={
              online
                ? `Backend connected${health.data?.version ? ` (v${health.data.version})` : ""}`
                : "Backend unreachable"
            }
            className={cn(
              "flex min-h-[44px] items-center gap-[10px] rounded-[10px] border-2 px-[12px] py-[10px] font-mono text-[11px] font-semibold uppercase tracking-[0.14em]",
              online
                ? "border-[#19E67A]/45 bg-[#19E67A]/10 text-[#19E67A]"
                : "border-[#FF2E2E]/55 bg-[#FF2E2E]/10 text-[#FF2E2E]",
            )}
          >
            <span
              aria-hidden="true"
              className={cn(
                "h-[8px] w-[8px] shrink-0 rounded-full",
                online
                  ? "sidebar-status-dot-online bg-[#19E67A]"
                  : "bg-[#FF2E2E]",
              )}
            />
            <span>{online ? "BACKEND ONLINE" : "BACKEND OFFLINE"}</span>
          </div>
        </div>
      </aside>
    </MotionConfig>
  );
}
