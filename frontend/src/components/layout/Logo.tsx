import * as React from "react";
import { cn } from "@/lib/utils";

export interface LogoProps extends React.SVGProps<SVGSVGElement> {
  /** Optional accessible title; defaults to decorative since adjacent brand text names the link. */
  decorative?: boolean;
}

/**
 * 68x68 inline SVG of the fallen blue snapback cap tilted ~-58deg on a flat red
 * shadow ellipse, with three cream motion streaks, dark blue panel seams,
 * two cream eyelets, dashed cream band/brim stitching, and a small gold brim sticker.
 */
export function Logo({ className, decorative = true, ...props }: LogoProps) {
  return (
    <svg
      width={68}
      height={68}
      viewBox="0 0 68 68"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden={decorative ? true : undefined}
      role={decorative ? undefined : "img"}
      className={cn("h-[68px] w-[68px] shrink-0 overflow-visible", className)}
      {...props}
    >
      {/* Flat red ellipse shadow under the fallen cap */}
      <ellipse cx="32" cy="58.5" rx="21" ry="4.2" fill="#FF2E2E" />

      {/* Three short cream motion streaks at top-left showing the drop */}
      <g className="sidebar-streaks">
        <path
          d="M15 7L19.5 16.5"
          stroke="#F4EFE3"
          strokeWidth="2.4"
          strokeLinecap="round"
        />
        <path
          d="M7.5 14L14 21.5"
          stroke="#F4EFE3"
          strokeWidth="2.4"
          strokeLinecap="round"
        />
        <path
          d="M4 23.5L11.5 28"
          stroke="#F4EFE3"
          strokeWidth="2.4"
          strokeLinecap="round"
        />
      </g>

      {/* Fallen blue snapback cap: landing squash/shake wrapper + hover tilt/scale wrapper */}
      <g className="sidebar-cap-land">
        <g className="sidebar-cap-hover-target">
          <g transform="translate(36 38) rotate(-58)">
            {/* Crown top button */}
            <circle cx="-2" cy="-20" r="2.1" fill="#1E4FD6" />

            {/* Structured snapback dome (#2F6BFF) */}
            <path
              d="M-18.5 5.5C-19.2 -10.5 -10.5 -19.2 -2 -19.2C7 -19.2 14 -11 14 5.5H-18.5Z"
              fill="#2F6BFF"
            />

            {/* Panel seams in dark blue (#1E4FD6) */}
            <path
              d="M-2 -19.2C-2.6 -10.5 -2.4 -1.5 -2 5.5"
              stroke="#1E4FD6"
              strokeWidth="1.6"
              strokeLinecap="round"
            />
            <path
              d="M-2 -19.2C-9.5 -11.5 -11.2 -2.5 -11 5.5"
              stroke="#1E4FD6"
              strokeWidth="1.5"
              strokeLinecap="round"
            />
            <path
              d="M-2 -19.2C5.2 -11.5 6.8 -2.5 6.5 5.5"
              stroke="#1E4FD6"
              strokeWidth="1.5"
              strokeLinecap="round"
            />

            {/* Two cream eyelets on the dome */}
            <circle cx="-7.2" cy="-9.2" r="1.55" fill="#F4EFE3" />
            <circle cx="3.2" cy="-9.2" r="1.55" fill="#F4EFE3" />

            {/* Band (#1E4FD6) */}
            <rect x="-19" y="4" width="33.5" height="6.2" rx="1.2" fill="#1E4FD6" />

            {/* Flat snapback brim (#1E4FD6) */}
            <path
              d="M12.5 4H25.2C27.4 4 28.4 5.4 28 7.3C27.6 9.1 25.8 10.2 23.2 10.2H12.5V4Z"
              fill="#1E4FD6"
            />

            {/* Dashed cream stitching on the band and brim */}
            <path
              d="M-17 7.1H12.5"
              stroke="#F4EFE3"
              strokeWidth="1.25"
              strokeLinecap="round"
              strokeDasharray="2.3 2.1"
            />
            <path
              d="M14.5 7.1H25.5"
              stroke="#F4EFE3"
              strokeWidth="1.2"
              strokeLinecap="round"
              strokeDasharray="2.1 2"
            />

            {/* Small gold sticker on the brim (no text or letters) */}
            <circle
              cx="21.5"
              cy="3.3"
              r="3.2"
              fill="#FFE500"
              stroke="#0B0B0B"
              strokeWidth="0.9"
            />
          </g>
        </g>
      </g>
    </svg>
  );
}
