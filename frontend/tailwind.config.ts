import type { Config } from "tailwindcss";

// NO-CAP AI design tokens — Neo-Brutalist Street Editorial system.
// Dark (default): jet-black canvas, electric yellow, signal red, neon green, crew purple.
// Light: crisp zine paper, heavy ink borders, identical brutalist sticker accents.
export default {
  darkMode: ["class"],
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    container: {
      center: true,
      padding: "1.5rem",
      screens: { "2xl": "1600px" },
    },
    extend: {
      colors: {
        border: "hsl(var(--border))",
        input: "hsl(var(--input))",
        ring: "hsl(var(--ring))",
        background: "hsl(var(--background))",
        foreground: "hsl(var(--foreground))",
        surface: {
          DEFAULT: "hsl(var(--surface))",
          muted: "hsl(var(--surface-muted))",
          raised: "hsl(var(--surface-raised))",
        },
        primary: {
          DEFAULT: "hsl(var(--primary))",
          foreground: "hsl(var(--primary-foreground))",
        },
        secondary: {
          DEFAULT: "hsl(var(--secondary))",
          foreground: "hsl(var(--secondary-foreground))",
        },
        muted: {
          DEFAULT: "hsl(var(--muted))",
          foreground: "hsl(var(--muted-foreground))",
        },
        accent: {
          DEFAULT: "hsl(var(--accent))",
          foreground: "hsl(var(--accent-foreground))",
        },
        destructive: {
          DEFAULT: "hsl(var(--destructive))",
          foreground: "hsl(var(--destructive-foreground))",
        },
        // Semantic verdict & brutalist sticker tokens
        supported: "hsl(var(--supported))",
        contradicted: "hsl(var(--contradicted))",
        insufficient: "hsl(var(--insufficient))",
        unavailable: "hsl(var(--unavailable))",
        sticker: {
          yellow: "hsl(var(--sticker-yellow))",
          red: "hsl(var(--sticker-red))",
          green: "hsl(var(--sticker-green))",
          purple: "hsl(var(--sticker-purple))",
        },
      },
      borderRadius: {
        lg: "var(--radius)",
        md: "var(--radius)",
        sm: "var(--radius)",
      },
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        grotesk: ["'Space Grotesk'", "Inter", "ui-sans-serif", "sans-serif"],
        display: ["'Anton'", "Impact", "sans-serif"],
        gothic: ["'Anton'", "Impact", "sans-serif"],
        mono: ["'JetBrains Mono'", "ui-monospace", "SFMono-Regular", "monospace"],
      },
      boxShadow: {
        metal: "3px 3px 0px 0px hsl(var(--shadow-color))",
        panel: "4px 4px 0px 0px hsl(var(--shadow-color))",
        brutal: "5px 5px 0px 0px hsl(var(--shadow-color))",
        glow: "4px 4px 0px 0px hsl(var(--accent))",
      },
      keyframes: {
        "fade-in": {
          from: { opacity: "0" },
          to: { opacity: "1" },
        },
        "slide-up": {
          from: { opacity: "0", transform: "translateY(6px)" },
          to: { opacity: "1", transform: "translateY(0)" },
        },
        shimmer: {
          "100%": { transform: "translateX(100%)" },
        },
        "pulse-ring": {
          "0%": { opacity: "0.7", transform: "scale(0.9)" },
          "100%": { opacity: "0", transform: "scale(1.5)" },
        },
        marquee: {
          "0%": { transform: "translateX(0%)" },
          "100%": { transform: "translateX(-50%)" },
        },
      },
      animation: {
        "fade-in": "fade-in 0.15s ease-out",
        "slide-up": "slide-up 0.2s ease-out",
        shimmer: "shimmer 1.6s infinite",
        "pulse-ring": "pulse-ring 1.4s ease-out infinite",
        marquee: "marquee 28s linear infinite",
      },
    },
  },
  plugins: [],
} satisfies Config;
