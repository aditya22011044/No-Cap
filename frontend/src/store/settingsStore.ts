import { create } from "zustand";
import { api, API_BASE_URL_STORAGE_KEY, setApiBaseUrl } from "@/lib/api";
import { useThemeStore } from "@/store/themeStore";
import type { AppSettings, ThemeMode } from "@/types";

interface SettingsState {
  settings: AppSettings;
  loading: boolean;
  saving: boolean;
  error: string | null;
  loaded: boolean;

  /** Local-only updater (used by controlled inputs before persistence). */
  patch: (partial: Partial<AppSettings>) => void;
  /** Persist the current settings to the backend and side-effect stores. */
  save: (partial?: Partial<AppSettings>) => Promise<void>;
  /** Fetch settings from the backend; falls back to local defaults on failure. */
  load: () => Promise<void>;
  /** Update the backend base URL locally and persist it for the API client. */
  setBackendBaseUrl: (url: string) => void;
}

const DEFAULT_SETTINGS: AppSettings = {
  backend_base_url: null,
  theme: "dark",
  verdict_threshold: 0.5,
  abstain_below_confidence: 0.45,
  hallucination_thresholds: {},
  annotation_preferences: {
    auto_advance: true,
    require_notes: false,
    default_task: "claim_verification",
  },
};

function readStoredBaseUrl(): string | null {
  try {
    return window.localStorage.getItem(API_BASE_URL_STORAGE_KEY);
  } catch {
    return null;
  }
}

function applySideEffects(settings: AppSettings): void {
  // Backend base URL affects the API client immediately.
  if (settings.backend_base_url) {
    setApiBaseUrl(settings.backend_base_url);
    try {
      window.localStorage.setItem(API_BASE_URL_STORAGE_KEY, settings.backend_base_url);
    } catch {
      /* ignore */
    }
  }
  if (settings.theme === "dark" || settings.theme === "light") {
    useThemeStore.getState().setTheme(settings.theme as ThemeMode);
  }
}

export const useSettingsStore = create<SettingsState>((set, get) => ({
  settings: { ...DEFAULT_SETTINGS, backend_base_url: readStoredBaseUrl() },
  loading: false,
  saving: false,
  error: null,
  loaded: false,

  patch: (partial) => set((state) => ({ settings: { ...state.settings, ...partial } })),

  setBackendBaseUrl: (url) => {
    const trimmed = url.trim();
    setApiBaseUrl(trimmed);
    try {
      window.localStorage.setItem(API_BASE_URL_STORAGE_KEY, trimmed);
    } catch {
      /* ignore */
    }
    set((state) => ({ settings: { ...state.settings, backend_base_url: trimmed } }));
  },

  save: async (partial) => {
    const merged = { ...get().settings, ...partial };
    set({ saving: true, error: null, settings: merged });
    applySideEffects(merged);
    try {
      const saved = await api.updateSettings(merged);
      const next = { ...merged, ...saved };
      set({ settings: next, saving: false, loaded: true });
      applySideEffects(next);
    } catch (error) {
      set({
        saving: false,
        error: error instanceof Error ? error.message : "Failed to save settings",
      });
    }
  },

  load: async () => {
    set({ loading: true, error: null });
    try {
      const remote = await api.getSettings();
      const merged: AppSettings = { ...DEFAULT_SETTINGS, ...remote };
      // A locally-configured base URL wins until the user changes it.
      if (!merged.backend_base_url) merged.backend_base_url = readStoredBaseUrl();
      set({ settings: merged, loading: false, loaded: true });
      applySideEffects(merged);
    } catch (error) {
      set({
        loading: false,
        loaded: true,
        error: error instanceof Error ? error.message : "Failed to load settings",
      });
    }
  },
}));
