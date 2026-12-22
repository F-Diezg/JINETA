// The page's entry point (phase 18): React draws <App> into <div id="root">,
// inside Mantine's provider (its theme and styles for every component).

import "@mantine/core/styles.css";
import "./style.css";

import { MantineProvider } from "@mantine/core";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App.jsx";
import Desktop from "./Desktop.jsx";
import { theme } from "./theme.js";

createRoot(document.getElementById("root")).render(
  <StrictMode>
    <MantineProvider theme={theme} defaultColorScheme="dark" forceColorScheme="dark">
      {location.search === "?desktop" ? <Desktop /> : <App />}
    </MantineProvider>
  </StrictMode>,
);
