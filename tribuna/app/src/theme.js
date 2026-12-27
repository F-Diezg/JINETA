// The page's look: Mantine's theme, and the colours of the scene.
//
// Sober, as a CAD program: neutral greys without a tint, square corners, thin
// lines, small type, panels docked to the edges. Colour is kept for what means
// something: steel blue for what is selected or acts, amber for the gates, green
// and red for how a lap ended. The names of the scene's colours are those of
// phase 13, so a lap's ending reads the same everywhere.

import { createTheme } from "@mantine/core";

export const COLORS = {
  background: 0x17191b,
  floor: 0x34383b,
  walls: 0x3a3e42,
  grid: 0x4d5358,
  edges: 0x7b8187,
  gate: 0xd99a3d,
  obstacle: 0x868e95,
  start: 0xd9dcde,
  flying: 0x63a9d6,
  finished: 0x5fb87c,
  crashed: 0xdd625b,
  timeout: 0x9a9fa3,
  overran: 0xdb94b8, // crossed the finish, crashed stopping (phase 17)
  unstopped: 0xb0a6d9, // crossed the finish, did not stop in time
  standing: 0xd9dcde, // a preview's drone, never flown (phase 15)
  plan: 0xe6e2cf, // the teacher's planned path (phase 17)
};

/** A colour of COLORS as CSS writes it ("#rrggbb"). */
export const css = (hex) => `#${hex.toString(16).padStart(6, "0")}`;

export const theme = createTheme({
  colors: {
    dark: [
      "#d9dcde", "#b9bdc0", "#969b9f", "#73787c", "#44494d",
      "#383c40", "#2b2f32", "#1f2224", "#191b1d", "#131516",
    ],
    steel: [
      "#e9f1f7", "#d0e0ec", "#abc7dc", "#85adcb", "#6697bc",
      "#5188b1", "#427ba6", "#346a96", "#2b5a80", "#1f4562",
    ],
  },
  primaryColor: "steel",
  primaryShade: 7,
  defaultRadius: 2,
  cursorType: "pointer",
  fontFamily: "Segoe UI Variable Text, Segoe UI, system-ui, sans-serif",
  fontFamilyMonospace: "Cascadia Mono, Consolas, ui-monospace, monospace",
  // Bahnschrift, Windows's DIN: the lettering of drawings and instruments.
  headings: { fontFamily: "Bahnschrift, Segoe UI, system-ui, sans-serif", fontWeight: "600" },
  components: {
    Button: { defaultProps: { size: "xs" } },
    ActionIcon: { defaultProps: { size: "md" } },
    TextInput: { defaultProps: { size: "xs" } },
    NumberInput: { defaultProps: { size: "xs" } },
    NativeSelect: { defaultProps: { size: "xs" } },
    Select: { defaultProps: { size: "xs" } },
    SegmentedControl: { defaultProps: { size: "xs" } },
    Slider: { defaultProps: { radius: 0, thumbSize: 10 } },
    Progress: { defaultProps: { radius: 0 } },
    Badge: { defaultProps: { radius: 2, fw: 500, tt: "none" } },
  },
});
