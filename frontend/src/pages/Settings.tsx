import * as React from "react";
import { Activity, Palette, RotateCcw, Save, Server, Sliders, Tag } from "lucide-react";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsList, TabsTrigger, TabsContent } from "@/components/ui/tabs";
import { PageHeader } from "@/components/common/PageHeader";
import { SettingSlider, SettingSwitch } from "@/components/common/FormControls";
import { useSettingsStore } from "@/store/settingsStore";
import { useThemeStore } from "@/store/themeStore";
import { useHealth } from "@/hooks/useHealth";
import { humanizeEnum } from "@/lib/utils";
import { HALLUCINATION_CATEGORIES } from "@/types";
import type { AnnotationTask, ThemeMode } from "@/types";

const ANNOTATION_TASKS: AnnotationTask[] = [
  "claim_verification",
  "label_correction",
  "grounding_validation",
  "segmentation_validation",
  "temporal_annotation",
  "counterfactual_review",
  "ambiguous",
];

/**
 * Settings — connection, verification thresholds, hallucination thresholds and
 * annotation preferences. Values are edited locally and persisted to the backend
 * with an explicit Save; the theme is also applied immediately.
 */
export default function SettingsPage() {
  const settings = useSettingsStore((s) => s.settings);
  const saving = useSettingsStore((s) => s.saving);
  const error = useSettingsStore((s) => s.error);
  const loaded = useSettingsStore((s) => s.loaded);
  const patch = useSettingsStore((s) => s.patch);
  const save = useSettingsStore((s) => s.save);
  const load = useSettingsStore((s) => s.load);
  const setBackendBaseUrl = useSettingsStore((s) => s.setBackendBaseUrl);

  const theme = useThemeStore((s) => s.theme);
  const setTheme = useThemeStore((s) => s.setTheme);

  const health = useHealth();
  const [baseUrl, setBaseUrl] = React.useState("");

  React.useEffect(() => {
    if (!loaded) void load();
  }, [loaded, load]);

  React.useEffect(() => {
    setBaseUrl(settings.backend_base_url ?? "");
  }, [settings.backend_base_url]);

  const verdictThreshold = settings.verdict_threshold ?? 0.5;
  const abstainBelow = settings.abstain_below_confidence ?? 0.45;
  const thresholds: Record<string, number> = settings.hallucination_thresholds ?? {};
  const prefs = settings.annotation_preferences;

  const applyBaseUrl = () => {
    setBackendBaseUrl(baseUrl);
    void save({ backend_base_url: baseUrl.trim() || null });
  };

  const applyTheme = (next: ThemeMode) => {
    setTheme(next);
    patch({ theme: next });
  };

  const updateThreshold = (category: string, value: number) => {
    patch({ hallucination_thresholds: { ...thresholds, [category]: value } });
  };

  return (
    <div className="space-y-4">
      <PageHeader
        eyebrow="System"
        title="Settings"
        description="Configure the backend connection, verification thresholds and annotation workflow. Changes are applied locally, then persisted to the backend on Save."
        actions={
          <div className="flex items-center gap-2">
            <Button variant="outline" size="sm" className="gap-1.5" onClick={() => void load()}>
              <RotateCcw className="h-3.5 w-3.5" /> Reload
            </Button>
            <Button size="sm" className="gap-1.5" loading={saving} onClick={() => void save()}>
              <Save className="h-3.5 w-3.5" /> Save
            </Button>
          </div>
        }
      />

      {error ? (
        <div className="rounded-md border border-contradicted/40 bg-contradicted/5 p-3">
          <p className="text-xs text-contradicted">{error}</p>
        </div>
      ) : null}

      <Tabs defaultValue="connection">
        <TabsList className="flex-wrap">
          <TabsTrigger value="connection">
            <Server className="h-3.5 w-3.5" /> Connection
          </TabsTrigger>
          <TabsTrigger value="verification">
            <Sliders className="h-3.5 w-3.5" /> Verification
          </TabsTrigger>
          <TabsTrigger value="hallucination">
            <Tag className="h-3.5 w-3.5" /> Hallucination Thresholds
          </TabsTrigger>
          <TabsTrigger value="annotation">
            <Palette className="h-3.5 w-3.5" /> Annotation
          </TabsTrigger>
        </TabsList>

        {/* ---- Connection ------------------------------------------------- */}
        <TabsContent value="connection">
          <div className="grid gap-4 lg:grid-cols-2">
            <Card>
              <CardHeader>
                <CardTitle>Backend Connection</CardTitle>
                <CardDescription>
                  Base URL of the NO-CAP AI API. Leave blank to use the Vite proxy
                  (<span className="font-mono">/api → localhost:8000</span>).
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                <div className="space-y-1.5">
                  <Label htmlFor="backend-url">Backend base URL</Label>
                  <div className="flex gap-2">
                    <Input
                      id="backend-url"
                      placeholder="http://localhost:8000"
                      value={baseUrl}
                      onChange={(e) => setBaseUrl(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") applyBaseUrl();
                      }}
                    />
                    <Button variant="outline" size="sm" onClick={applyBaseUrl}>
                      Apply
                    </Button>
                  </div>
                </div>
                <Separator />
                <div className="flex items-center justify-between text-xs">
                  <span className="text-muted-foreground">Theme</span>
                  <Select
                    value={theme}
                    onChange={(e) => applyTheme(e.target.value as ThemeMode)}
                    options={[
                      { value: "dark", label: "No-Cap Black (dark)" },
                      { value: "light", label: "Zine Paper (light)" },
                    ]}
                    className="h-8 w-48 text-xs"
                  />
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardHeader className="flex-row items-center justify-between space-y-0">
                <CardTitle className="flex items-center gap-2">
                  <Activity className="h-3.5 w-3.5 text-accent" /> Backend Status
                </CardTitle>
                <Button
                  variant="outline"
                  size="sm"
                  onClick={() => void health.refetch()}
                  loading={health.isFetching}
                >
                  Check
                </Button>
              </CardHeader>
              <CardContent className="space-y-2">
                {health.isLoading ? (
                  <p className="text-xs text-muted-foreground">Contacting backend…</p>
                ) : health.isError ? (
                  <div className="flex items-center gap-2">
                    <Badge variant="contradicted">Unreachable</Badge>
                    <span className="text-xs text-muted-foreground">
                      The backend did not respond. Verify the base URL above.
                    </span>
                  </div>
                ) : (
                  <>
                    <Row label="Status" value={health.data?.status ?? "—"} />
                    <Row label="Version" value={health.data?.version ?? "—"} />
                    <Row
                      label="Uptime"
                      value={
                        health.data?.uptime_seconds !== null &&
                        health.data?.uptime_seconds !== undefined
                          ? `${Math.round(health.data.uptime_seconds)}s`
                          : "—"
                      }
                    />
                    <Row label="Database" value={health.data?.database ?? "—"} />
                    <Row
                      label="Models loaded"
                      value={
                        health.data?.models_loaded !== null &&
                        health.data?.models_loaded !== undefined
                          ? String(health.data.models_loaded)
                          : "—"
                      }
                    />
                    {health.data?.message ? (
                      <p className="pt-1 text-xs text-muted-foreground">{health.data.message}</p>
                    ) : null}
                  </>
                )}
              </CardContent>
            </Card>
          </div>
        </TabsContent>

        {/* ---- Verification ----------------------------------------------- */}
        <TabsContent value="verification">
          <Card className="max-w-2xl">
            <CardHeader>
              <CardTitle>Verification Thresholds</CardTitle>
              <CardDescription>
                Confidence thresholds used when collapsing evidence into a verdict
                and when deciding to abstain.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <SettingSlider
                label="Verdict threshold"
                value={verdictThreshold}
                onChange={(value) => patch({ verdict_threshold: value })}
                min={0}
                max={1}
                step={0.01}
              />
              <SettingSlider
                label="Abstain below confidence"
                value={abstainBelow}
                onChange={(value) => patch({ abstain_below_confidence: value })}
                min={0}
                max={1}
                step={0.01}
              />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                Support requires the calibrated confidence to meet the verdict
                threshold; below the abstention threshold the system returns
                INSUFFICIENT_EVIDENCE rather than guessing.
              </p>
            </CardContent>
          </Card>
        </TabsContent>

        {/* ---- Hallucination thresholds ----------------------------------- */}
        <TabsContent value="hallucination">
          <Card className="max-w-3xl">
            <CardHeader className="flex-row items-center justify-between space-y-0">
              <div className="space-y-1">
                <CardTitle>Hallucination Category Thresholds</CardTitle>
                <CardDescription>
                  Per-category decision thresholds. Unset categories fall back to the
                  default of 0.50.
                </CardDescription>
              </div>
              <Button
                variant="outline"
                size="sm"
                className="gap-1.5"
                onClick={() => patch({ hallucination_thresholds: {} })}
                disabled={Object.keys(thresholds).length === 0}
              >
                <RotateCcw className="h-3.5 w-3.5" /> Reset
              </Button>
            </CardHeader>
            <CardContent className="grid gap-x-6 gap-y-4 sm:grid-cols-2">
              {HALLUCINATION_CATEGORIES.map((category) => (
                <SettingSlider
                  key={category}
                  label={humanizeEnum(category)}
                  value={thresholds[category] ?? 0.5}
                  onChange={(value) => updateThreshold(category, value)}
                  min={0}
                  max={1}
                  step={0.01}
                />
              ))}
            </CardContent>
          </Card>
        </TabsContent>

        {/* ---- Annotation ------------------------------------------------- */}
        <TabsContent value="annotation">
          <Card className="max-w-2xl">
            <CardHeader>
              <CardTitle>Annotation Preferences</CardTitle>
              <CardDescription>
                Defaults applied in the Annotation Studio review workflow.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-5">
              <SettingSwitch
                label="Auto-advance to the next item after saving"
                checked={prefs?.auto_advance ?? true}
                onChange={(checked) =>
                  patch({ annotation_preferences: { ...prefs, auto_advance: checked } })
                }
              />
              <Separator />
              <SettingSwitch
                label="Require notes on every review"
                checked={prefs?.require_notes ?? false}
                onChange={(checked) =>
                  patch({ annotation_preferences: { ...prefs, require_notes: checked } })
                }
              />
              <Separator />
              <div className="flex items-center justify-between">
                <span className="text-xs text-muted-foreground">Default task type</span>
                <Select
                  value={prefs?.default_task ?? "claim_verification"}
                  onChange={(e) =>
                    patch({
                      annotation_preferences: {
                        ...prefs,
                        default_task: e.target.value as AnnotationTask,
                      },
                    })
                  }
                  options={ANNOTATION_TASKS.map((task) => ({
                    value: task,
                    label: humanizeEnum(task),
                  }))}
                  className="h-8 w-56 text-xs"
                />
              </div>
            </CardContent>
          </Card>
        </TabsContent>
      </Tabs>
    </div>
  );
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-muted-foreground">{label}</span>
      <span className="font-mono tabular-nums text-foreground">{value}</span>
    </div>
  );
}
