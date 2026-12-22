// The page (phase 18): the recordings in 3D under Mantine's panels. The feed
// asks the server for the run, the engine draws it every frame, the panels
// show it a few times a second; the keys and buttons act on the player.

import { Anchor, AppShell, Center, Stack, Text } from "@mantine/core";
import { useEffect, useMemo, useState } from "react";

import { Engine } from "./engine.js";
import { Feed } from "./feed.js";
import Charts from "./panels/Charts.jsx";
import { Help, LapPanel, TopBar, Waiting, useSnapshot } from "./panels/Panels.jsx";
import Scene from "./scene/Scene.jsx";
import { useStore, view } from "./store.js";

/** What every key and button does (`act(name, value)`). */
function actions(feed, engine) {
  const player = feed.player;
  const toggle = (name) => view.set({ [name]: !view.get()[name] });
  return {
    pause: () => player.togglePause(),
    next: () => player.next(),
    previous: () => player.previous(),
    first: () => player.first(),
    newest: () => player.newest(),
    faster: () => player.faster(),
    slower: () => player.slower(),
    goTo: (index) => player.goTo(index),
    seek: (t) => player.seek(t),
    course: () => player.nextCourse(),
    follow: () => {
      if (view.get().follow) {
        view.set({ follow: false, overview: view.get().overview + 1 });
      } else if (engine.startFollowing()) {
        view.set({ follow: true });
      }
    },
    hitbox: () => toggle("hitbox"),
    plan: () => toggle("plan"),
    panels: () => toggle("panels"),
    room: () => view.set({ follow: false, overview: view.get().overview + 1 }),
  };
}

const PLAY_KEYS = {
  " ": "pause",
  ArrowRight: "next",
  ArrowLeft: "previous",
  Home: "first",
  End: "newest",
  l: "faster",
  "+": "faster",
  k: "slower",
  "-": "slower",
  c: "course",
};
const VIEW_KEYS = {
  g: "follow",
  h: "hitbox",
  t: "plan",
  p: "panels",
  r: "room",
};

// The film (phase 17): the page at `/?film` shows only the scene, and draws a
// picture when the film asks (Scene's <Film>).
const FILMING = new URLSearchParams(window.location.search).has("film");
if (FILMING) view.set({ panels: false });

// One server has one source. A hash chooses a screen, never a file. Old
// links and the dev server open at /: wait for the first poll to tell a
// preview from a run (even a run with no recordings yet).
function useScreen(source) {
  const [hash, setHash] = useState(() => window.location.hash);
  useEffect(() => {
    const changed = () => setHash(window.location.hash);
    window.addEventListener("hashchange", changed);
    return () => window.removeEventListener("hashchange", changed);
  }, []);
  const screen = hash === "#/run" || hash === "#/preview" ? hash.slice(2) : source;
  useEffect(() => {
    if (FILMING || !screen) return;
    if (hash !== `#/${screen}`) {
      // Repair the current entry without trapping the Back button.
      window.history.replaceState(null, "", `#/${screen}`);
      setHash(window.location.hash);
    }
    document.title = `Jineta · ${screen}`;
  }, [hash, screen]);
  return screen;
}

function OtherSource({ source }) {
  return (
    <Center h="100dvh">
      <Stack align="center" gap="xs">
        <Text>
          {source === "run" ? "This window has a run open." : "This window has a course open."}
        </Text>
        <Anchor href={`#/${source}`}>Show the {source}</Anchor>
      </Stack>
    </Center>
  );
}

export default function App({ desktop = false }) {
  const feed = useMemo(() => new Feed(), []);
  const engine = useMemo(() => new Engine(feed), [feed]);
  const act = useMemo(() => {
    const all = actions(feed, engine);
    return (name, value) => all[name]?.(value);
  }, [feed, engine]);
  const snapshot = useSnapshot(engine);
  const panels = useStore(view, (v) => v.panels);
  const { source } = snapshot;
  const screen = useScreen(source);
  const other = source && screen !== source;
  const preview = screen === "preview";

  useEffect(() => {
    feed.start();
    return () => feed.stop();
  }, [feed]);

  useEffect(() => {
    if (FILMING || other) return;
    const onKey = (event) => {
      if (event.target?.matches?.("input:not([type=range]), textarea, [contenteditable=true]")) return;
      const key = event.key.length === 1 ? event.key.toLowerCase() : event.key;
      const name = VIEW_KEYS[key] ?? (!preview && PLAY_KEYS[key]);
      if (!name || event.ctrlKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      document.activeElement?.blur?.(); // a slider would take the arrows too
      act(name);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [act, other, preview]);

  useEffect(() => {
    window.tribuna = { ...window.tribuna, feed, act };
  }, [feed, act]);

  const charts = panels && !other && screen === "run" && snapshot.total > 0;
  useEffect(() => {
    view.set({ charts }); // the space the panels leave for the scene changed
  }, [charts]);

  const scene = (
    <div className="scene">
      <Scene engine={engine} filming={FILMING} />
    </div>
  );
  if (FILMING) return scene;

  return (
    <AppShell header={{ height: 72, offset: false }} withBorder={false} padding={0}>
      {panels && !other && (
        <AppShell.Header bg="transparent" p={12}>
          <TopBar snapshot={snapshot} act={act} preview={preview} />
        </AppShell.Header>
      )}
      <AppShell.Main data-screen={screen}>
        {other ? (
          <OtherSource source={source} />
        ) : (
          <>
            {scene}
            {panels && <LapPanel snapshot={snapshot} />}
            {charts && (
              <Charts feed={feed} snapshot={snapshot} onPick={(index) => act("goTo", index)} />
            )}
            {panels && !desktop && <Help preview={preview} />}
            {snapshot.total === 0 && <Waiting />}
          </>
        )}
      </AppShell.Main>
    </AppShell>
  );
}
