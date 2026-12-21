// A small store (phase 18): values that several parts of the page read and
// change (the panels shown, the camera following a drone, the hitbox...).
// React components read it with `useStore` and draw again when it changes;
// the scene's per-frame code reads it with `get()`, without React.

import { useSyncExternalStore } from "react";

export function createStore(initial) {
  let state = initial;
  const listeners = new Set();
  return {
    get: () => state,
    set(patch) {
      state = { ...state, ...patch };
      for (const listener of listeners) listener();
    },
    subscribe(listener) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
  };
}

/** A value of the store (`select` picks it); the component draws again when
 * it changes. */
export function useStore(store, select) {
  return useSyncExternalStore(store.subscribe, () => select(store.get()));
}

/** What the viewer shows besides the recordings. */
export const view = createStore({
  panels: true, // the bar, the laps and the charts over the scene (p)
  follow: false, // the camera follows the first drone (g)
  hitbox: false, // the first drone's collision spheres (h)
  plan: true, // the teacher's planned path, where a recording has one (t)
  charts: false, // the training's charts are shown (not in a preview)
  course: null, // the course on screen, as the server sent it
  overview: 0, // goes up to ask for the whole room in view (r)
});
