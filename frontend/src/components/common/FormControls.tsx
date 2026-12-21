import { Upload } from "lucide-react";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { cn } from "@/lib/utils";

export interface SettingSliderProps {
  label: string;
  value: number;
  onChange: (value: number) => void;
  min?: number;
  max?: number;
  step?: number;
  digits?: number;
  className?: string;
}

/** Labelled 0–1 style slider with a live mono readout. */
export function SettingSlider({
  label,
  value,
  onChange,
  min = 0,
  max = 1,
  step = 0.05,
  digits = 2,
  className,
}: SettingSliderProps) {
  return (
    <div className={cn("space-y-1.5", className)}>
      <div className="flex items-center justify-between text-[11px]">
        <span className="text-muted-foreground">{label}</span>
        <span className="font-mono text-foreground">{value.toFixed(digits)}</span>
      </div>
      <Slider value={value} min={min} max={max} step={step} onValueChange={onChange} />
    </div>
  );
}

export interface SettingSwitchProps {
  label: string;
  checked: boolean;
  onChange: (value: boolean) => void;
  className?: string;
}

/** Labelled switch aligned to the right. */
export function SettingSwitch({ label, checked, onChange, className }: SettingSwitchProps) {
  return (
    <div className={cn("flex items-center justify-between", className)}>
      <span className="text-xs text-muted-foreground">{label}</span>
      <Switch checked={checked} onCheckedChange={onChange} />
    </div>
  );
}

export interface FileFieldProps {
  id: string;
  label: string;
  file: File | null;
  onFile: (file: File | null) => void;
  accept?: string;
  hint?: string;
  className?: string;
}

/** Labelled, styled file picker (uses a native input under the hood). */
export function FileField({ id, label, file, onFile, accept, hint, className }: FileFieldProps) {
  return (
    <div className={cn("space-y-1.5", className)}>
      <Label htmlFor={id}>{label}</Label>
      <label
        htmlFor={id}
        className="flex cursor-pointer items-center justify-between gap-2 rounded-md border border-dashed border-border bg-surface-muted/40 px-3 py-2.5 text-xs text-muted-foreground transition-colors hover:border-accent/50"
      >
        <span className="truncate">{file ? file.name : hint ?? "Choose a file…"}</span>
        <Upload className="h-3.5 w-3.5" />
      </label>
      <input
        id={id}
        type="file"
        accept={accept}
        className="hidden"
        onChange={(e) => onFile(e.target.files?.[0] ?? null)}
      />
    </div>
  );
}
