import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import path from "node:path";

// NO-CAP AI frontend. The backend (FastAPI/Uvicorn) is expected on :8000 by default
// (overridable via VITE_BACKEND_URL). All /api/* requests are proxied so the SPA
// can call same-origin paths.
const backendTarget = process.env.VITE_BACKEND_URL || "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    host: "127.0.0.1",
    proxy: {
      "/api": {
        target: backendTarget,
        changeOrigin: true,
        secure: false,
        // Server-Sent Events must not be buffered.
        ws: false,
      },
    },
  },
  build: {
    outDir: "dist",
    sourcemap: false,
    chunkSizeWarningLimit: 1400,
  },
});
