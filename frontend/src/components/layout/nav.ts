import {
  Activity,
  Boxes,
  Cpu,
  Crosshair,
  Database,
  FileCheck2,
  FlaskConical,
  Gauge,
  GitCompare,
  History,
  Image as ImageIcon,
  LayoutDashboard,
  Layers,
  Network,
  Pencil,
  Settings,
  ShieldCheck,
  Trophy,
  Video,
  type LucideIcon,
} from "lucide-react";

export interface SidebarNavItem {
  label: string;
  number: string;
  href: string;
  group: "SIDE A / TRACKLIST" | "SIDE B / THE LAB";
}

export const SIDEBAR_NAV_ITEMS: SidebarNavItem[] = [
  {
    number: "01",
    label: "Command Centre",
    href: "/",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "02",
    label: "Image Intelligence",
    href: "/image",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "03",
    label: "Video Intelligence",
    href: "/video",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "04",
    label: "Claim Verification",
    href: "/claim",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "05",
    label: "Hallucination Prevention",
    href: "/prevention",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "06",
    label: "Visual Grounding",
    href: "/grounding",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "07",
    label: "Segmentation Intelligence",
    href: "/segmentation",
    group: "SIDE A / TRACKLIST",
  },
  {
    number: "08",
    label: "Evidence Explorer",
    href: "/evidence",
    group: "SIDE B / THE LAB",
  },
  {
    number: "09",
    label: "Research Lab",
    href: "/research",
    group: "SIDE B / THE LAB",
  },
  {
    number: "10",
    label: "Counterfactual Lab",
    href: "/counterfactual",
    group: "SIDE B / THE LAB",
  },
];

export interface NavItem {
  track: string;
  label: string;
  path: string;
  icon: LucideIcon;
  description: string;
}

export interface NavGroup {
  id: string;
  label: string;
  collapsible?: boolean;
  items: NavItem[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    id: "side-a",
    label: "SIDE A / TRACKLIST",
    items: [
      {
        track: "01",
        label: "Command Centre",
        path: "/",
        icon: LayoutDashboard,
        description: "System readiness, analyses, benchmarks and GPU status",
      },
      {
        track: "02",
        label: "Image Intelligence",
        path: "/image",
        icon: ImageIcon,
        description: "Verify claims against a single image with visual evidence",
      },
      {
        track: "03",
        label: "Video Intelligence",
        path: "/video",
        icon: Video,
        description: "Temporal claim verification with timestamp-linked evidence",
      },
      {
        track: "04",
        label: "Claim Verification",
        path: "/claim",
        icon: FileCheck2,
        description: "Verify a free-text claim, optionally against an image",
      },
      {
        track: "05",
        label: "Hallucination Prevention",
        path: "/prevention",
        icon: ShieldCheck,
        description: "Reactive vs. proactive generation pipelines",
      },
      {
        track: "06",
        label: "Visual Grounding",
        path: "/grounding",
        icon: Crosshair,
        description: "Open-vocabulary object grounding and reliability",
      },
      {
        track: "07",
        label: "Segmentation Intelligence",
        path: "/segmentation",
        icon: Layers,
        description: "Mask generation, quality and grounding reliability",
      },
    ],
  },
  {
    id: "side-b",
    label: "SIDE B / THE LAB",
    items: [
      {
        track: "08",
        label: "Evidence Explorer",
        path: "/evidence",
        icon: Network,
        description: "Browse the claim–evidence graph with provenance and retrieval",
      },
      {
        track: "09",
        label: "Research Lab",
        path: "/research",
        icon: FlaskConical,
        description: "Comparisons, metrics, calibration and ablations",
      },
      {
        track: "10",
        label: "Counterfactual Lab",
        path: "/counterfactual",
        icon: GitCompare,
        description: "Original vs. counterfactual grounding comparison",
      },
    ],
  },
  {
    id: "side-c",
    label: "BONUS TRACKS / OPS",
    collapsible: true,
    items: [
      {
        track: "11",
        label: "Uncertainty Lab",
        path: "/uncertainty",
        icon: Gauge,
        description: "Answerability, coverage, calibration and abstention",
      },
      {
        track: "12",
        label: "Stress Testing Lab",
        path: "/stress",
        icon: Activity,
        description: "Perturbation severity vs. prediction stability",
      },
      {
        track: "13",
        label: "HallusionBench",
        path: "/hallusionbench",
        icon: Trophy,
        description: "Visual illusion / language hallucination benchmark",
      },
      {
        track: "14",
        label: "HalluSegBench",
        path: "/hallusegbench",
        icon: Boxes,
        description: "Counterfactual segmentation hallucination benchmark",
      },
      {
        track: "15",
        label: "Model Registry",
        path: "/models",
        icon: Cpu,
        description: "Artifact state, checkpoints and the capability matrix",
      },
      {
        track: "16",
        label: "Dataset Intelligence",
        path: "/datasets",
        icon: Database,
        description: "Audit of local and remote dataset availability",
      },
      {
        track: "17",
        label: "Analysis History",
        path: "/history",
        icon: History,
        description: "Past analyses, corrections and stored results",
      },
      {
        track: "18",
        label: "Annotation Studio",
        path: "/annotation",
        icon: Pencil,
        description: "Human review, validation and temporal annotation",
      },
    ],
  },
];

/** Global settings control — reachable from sidebar footer, subpage bar, and command palette. */
export const SETTINGS_ITEM: NavItem = {
  track: "99",
  label: "Settings",
  path: "/settings",
  icon: Settings,
  description: "Backend URL, theme, thresholds and preferences",
};

export const ALL_NAV_ITEMS: NavItem[] = [
  ...NAV_GROUPS.flatMap((group) => group.items),
  SETTINGS_ITEM,
];
