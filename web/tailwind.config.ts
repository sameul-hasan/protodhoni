import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        display: ["var(--font-display)", "sans-serif"],
        sans: ["var(--font-sans)", "var(--font-bangla)", "sans-serif"],
        bangla: ["var(--font-bangla)", "sans-serif"],
        mono: ["var(--font-mono)", "monospace"],
      },
      colors: {
        canvas: "#F7F7F5",
        surface: "#FFFFFF",
        ink: "#111413",
        muted: "#5C6360",
        line: "#E4E4E0",
        accent: {
          DEFAULT: "#0F6658",
          soft: "#EEF6F4",
        },
        danger: {
          DEFAULT: "#C53B27",
          soft: "#FBF0EE",
        },
        warn: {
          DEFAULT: "#A65E00",
          soft: "#FCF6EC",
        },
      },
    },
  },
  plugins: [],
};

export default config;
