// The page (phase 18): the recordings in 3D under Mantine's panels. The feed
// asks the server for the run, the engine draws it every frame, the panels
// show it a few times a second; the keys and buttons act on the player.

import { useEffect, useMemo } from "react";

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

const KEYS = {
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

export default function App() {
  const feed = useMemo(() => new Feed(), []);
  const engine = useMemo(() => new Engine(feed), [feed]);
  const act = useMemo(() => {
    const all = actions(feed, engine);
    return (name, value) => all[name]?.(value);
  }, [feed, engine]);
  const snapshot = useSnapshot(engine);
  const panels = useStore(view, (v) => v.panels);

  useEffect(() => {
    feed.start();
    return () => feed.stop();
  }, [feed]);

  useEffect(() => {
    const onKey = (event) => {
      const name = KEYS[event.key] ?? KEYS[event.key.toLowerCase()];
      if (!name || event.ctrlKey || event.altKey || event.metaKey) return;
      event.preventDefault();
      document.activeElement?.blur?.(); // a slider would take the arrows too
      act(name);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [act]);

  useEffect(() => {
    window.tribuna = { ...window.tribuna, feed, act };
  }, [feed, act]);

  const charts = panels && !snapshot.preview && snapshot.total > 0;
  useEffect(() => {
    view.set({ charts }); // the space the panels leave for the scene changed
  }, [charts]);

  return (
    <>
      <div className="scene">
        <Scene engine={engine} filming={FILMING} />
      </div>
      {panels && !FILMING && (
        <>
          <TopBar snapshot={snapshot} act={act} />
          <LapPanel snapshot={snapshot} />
          {charts && (
            <Charts feed={feed} snapshot={snapshot} onPick={(index) => act("goTo", index)} />
          )}
          <Help />
        </>
      )}
      {snapshot.total === 0 && !FILMING && <Waiting />}
    </>
  );
}
