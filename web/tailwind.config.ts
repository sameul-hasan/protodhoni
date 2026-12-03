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
        canvas: "#F6F5F0",
        surface: "#FFFFFF",
        ink: "#121716",
        muted: "#5A6360",
        line: "#E5E3DC",
        accent: {
          DEFAULT: "#0D6659",
          soft: "#EAF4F1",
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
