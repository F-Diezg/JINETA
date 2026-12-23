// How Vite compiles the viewer's page (phase 18).
//
// `npm run build` (in tribuna/app) reads src/ and the packages in
// node_modules/ and writes one ready page to tribuna/web/: index.html, one
// JavaScript file, one CSS file, and LICENSES.txt (the licence of every
// package bundled into the page: three.js, React, Mantine...). Python serves that folder as it is, so
// Jineta runs without Node.js; Node.js is needed only to change the page.
//
// The build also writes build.json beside the page: the SHA-256 of every
// source it was made from. A test (tests/test_tribuna_app.py) computes them
// again, so a change to the sources without `npm run build` fails pytest.

import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const HERE = dirname(fileURLToPath(import.meta.url)); // tribuna/app
const OUT = resolve(HERE, "../web");
const SKIP = new Set(["node_modules", ".vite"]);
// Sources outside this folder that the page imports (none).
const OUTSIDE = [];

/** Every source file of the page, as paths relative to tribuna/app with "/". */
function sources(folder = HERE) {
  const found = [];
  for (const entry of readdirSync(folder, { withFileTypes: true })) {
    if (SKIP.has(entry.name)) continue;
    const path = join(folder, entry.name);
    if (entry.isDirectory()) found.push(...sources(path));
    else found.push(relative(HERE, path).split("\\").join("/"));
  }
  return found;
}

/** A file's SHA-256 with Windows line ends read as "\n" (Git may write either). */
function digest(path) {
  const text = readFileSync(resolve(HERE, path), "utf8").replaceAll("\r\n", "\n");
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function buildRecord() {
  return {
    name: "jineta-build-record",
    closeBundle() {
      // Some packages' licences come with Windows line ends: one kind for all,
      // so a rebuild on another computer changes nothing in Git.
      const licences = join(OUT, "LICENSES.txt");
      writeFileSync(licences, readFileSync(licences, "utf8").replaceAll("\r\n", "\n"));
      const files = {};
      for (const path of [...sources(), ...OUTSIDE].sort()) files[path] = digest(path);
      const record = { note: "written by `npm run build`; see vite.config.js", files };
      writeFileSync(join(OUT, "build.json"), `${JSON.stringify(record, null, 2)}\n`);
    },
  };
}

export default defineConfig({
  root: HERE,
  base: "./", // the page's files are asked for next to it, wherever it is served
  plugins: [react(), buildRecord()],
  build: {
    outDir: OUT,
    emptyOutDir: true,
    license: { fileName: "LICENSES.txt" },
    chunkSizeWarningLimit: 2500, // [kB] three.js alone is ~700 kB: one file is fine offline
    // Fixed names (no content hash): a rebuild changes the same files in Git,
    // and the server tells the window never to keep an old copy.
    rollupOptions: {
      output: {
        entryFileNames: "assets/page.js",
        chunkFileNames: "assets/[name].js",
        assetFileNames: "assets/[name][extname]",
      },
    },
  },
  server: {
    // `npm run dev`: the page with instant reloads, its /api and /models
    // asked of a viewer started with `python -m tribuna <run> --port 8765
    // --browser`.
    proxy: { "/api": "http://127.0.0.1:8765", "/models": "http://127.0.0.1:8765" },
  },
});
