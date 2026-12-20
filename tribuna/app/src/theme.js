// The page's look (phase 18): Mantine's theme, and the colours of the scene.
// The scene's colours are those of the page before phase 18, so a lap's
// ending reads the same in both.

import { createTheme } from "@mantine/core";

export const COLORS = {
  background: 0x0b0f15,
  floor: 0x151b24,
  walls: 0x1b2433,
  grid: 0x253042,
  edges: 0x5d6b80,
  gate: 0xff9f1c,
  obstacle: 0x6f8fb8,
  start: 0xe8edf5,
  flying: 0x4fb3ff,
  finished: 0x3ddc84,
  crashed: 0xff5c5c,
  timeout: 0x9aa4b2,
  overran: 0xff9ed2, // crossed the finish, crashed stopping (phase 17)
  unstopped: 0xc6b8ff, // crossed the finish, did not stop in time
  standing: 0xe8edf5, // a preview's drone, never flown (phase 15)
  plan: 0xf5f1d6, // the teacher's planned path (phase 17)
};

/** A colour of COLORS as CSS writes it ("#rrggbb"). */
export const css = (hex) => `#${hex.toString(16).padStart(6, "0")}`;

export const theme = createTheme({
  primaryColor: "orange",
  defaultRadius: "md",
  fontFamily: "Inter, Segoe UI, system-ui, sans-serif",
  fontFamilyMonospace: "Cascadia Mono, Consolas, ui-monospace, monospace",
});
