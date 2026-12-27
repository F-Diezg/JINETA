// The course editor's state and what can be done to it (phase 21). The course
// being drawn and its history live in a store of their own (store.js), outside
// React: leaving the screen and coming back finds them as they were.
//
// Every change goes one way: `commit` keeps the new course as a step that can be
// undone, and asks Python to judge it (estribo/editor.py). The answer brings the
// text of its file, which goes into the document that Builder, the checks and a
// training share, and every problem, or the teacher's path. While a part is being
// dragged it is only `live`: drawn, not yet a step.

import { createStore } from "../store.js";
import {
  added,
  duplicated,
  headingTo,
  heightOf,
  history,
  movedPart,
  newPart,
  partOf,
  placeOf,
  raisedPart,
  redone,
  removed,
  reordered,
  step,
  turnedPart,
  undone,
  withPart,
} from "./course.js";

export const SNAPS = [0, 0.1, 0.25, 0.5, 1]; // [m]
export const TURN = 15; // [deg] of a key press, and of the ring
const IDLE = 500; // [ms] without changes before the lap times are planned

const fresh = {
  h: null, // the course and its history (course.js)
  source: null, // the document's text this course is
  original: null, // its text on disk, while nothing has changed it
  saved: null, // the course on disk, as text
  comments: "", // the file's first comments, kept
  broken: null, // why the document's text cannot be drawn
  selected: null, // a part's name, null for the room
  placing: null, // the palette's part in hand: { id, at, turn, held }
  live: null, // the part being dragged: { ref, part }
  grid: 0.25,
  verdict: null, // Python's judgement of the course: { problems, path, drone }
  pace: "",
  drone: null, // the drone open in Builder, to draw it
  flying: false,
  flight: null, // the laps last flown
  notice: null, // an error to tell
  overview: { top: false, count: 0 }, // asks the camera for the whole room
};
export const editor = createStore(fresh);

/** The course as drawn now: with the part being dragged where it is. */
export function drawn({ h, live }) {
  return live ? withPart(h.now, live.ref, live.part) : h.now;
}

/** Ask Python; an error becomes an Error. */
async function ask(action, arg = null) {
  const reply = await window.pywebview.api.call(action, arg);
  if (reply.error) throw new Error(reply.error);
  return reply;
}

let publish = () => {}; // the document's new text, to the page
let asked = 0; // the judgements asked for: only the last one's answer counts
let idle = null;

export const connect = (toDocument) => (publish = toDocument);

/** Draw a document, unless it is the one being drawn. */
export async function open(doc) {
  if (doc.text === editor.get().source) {
    if (!doc.dirty) {
      const now = JSON.stringify(editor.get().h.now);
      editor.set({ saved: now, original: doc.text });
    }
    return judge(false);
  }
  const { grid, drone, overview } = editor.get();
  const kept = { grid, drone, overview, source: doc.text };
  try {
    const { course, comments } = await ask("course:open", { text: doc.text });
    editor.set({
      ...fresh,
      ...kept,
      comments,
      h: history(course),
      original: doc.dirty ? null : doc.text,
      saved: doc.dirty ? null : JSON.stringify(course),
      overview: { top: false, count: overview.count + 1 },
    });
    return judge(false);
  } catch (error) {
    asked++;
    editor.set({ ...fresh, ...kept, broken: error.message });
  }
}

/** The course judged; `changed` (it is a new step): its text to the document. */
async function judge(changed = true) {
  const turn = ++asked;
  clearTimeout(idle);
  const { h, comments } = editor.get();
  const course = h.now;
  try {
    const { text, ...verdict } = await ask("course:judge", { course, comments });
    if (turn !== asked) return;
    const { saved, original } = editor.get();
    editor.set({ verdict, pace: "" });
    if (changed) {
      const clean = original !== null && saved === JSON.stringify(course);
      const source = clean ? original : text;
      editor.set({ source });
      publish(source, !clean);
    }
    if (!verdict.problems.length) {
      idle = setTimeout(async () => {
        const { words } = await ask("course:pace", { course }).catch(() => ({ words: "" }));
        if (turn === asked) editor.set({ pace: words });
      }, IDLE);
    }
  } catch (error) {
    if (turn === asked) editor.set({ verdict: { problems: [error.message], path: null } });
  }
}

/** The drone to stand on the start. */
export async function fetchDrone() {
  editor.set({ drone: await ask("course:drone").catch(() => null) });
}

/** A new course: one more step. */
export function commit(course, selected = editor.get().selected) {
  const { h } = editor.get();
  const next = step(h, course);
  editor.set({ h: next, live: null, selected });
  if (next === h) return;
  editor.set({ flight: null });
  return judge();
}

function travel(move) {
  const { h, selected } = editor.get();
  const next = move(h);
  if (next === h) return;
  editor.set({
    h: next,
    live: null,
    flight: null,
    selected: partOf(next.now, selected) ? selected : null,
  });
  judge();
}

/** The part of the palette in hand, placed at [x, y]. */
export function place(at, keep = false) {
  const { h, placing, grid } = editor.get();
  if (!placing) return;
  const part = newPart(h.now, placing.id, at, grid, placing.turn);
  const [course, ref] = added(h.now, part.thickness ? "gate" : "obstacle", part);
  editor.set({ placing: keep ? { ...placing, held: false } : null });
  commit(course, ref);
}

/** The selected part changed by `change(part, course)`: drawn (`live`) or kept. */
export function alter(change, live = false) {
  const { h, selected } = editor.get();
  const part = partOf(h.now, selected);
  if (!part) return;
  const next = change(part, h.now);
  if (live) editor.set({ live: { ref: selected, part: next } });
  else commit(withPart(h.now, selected, next));
}

/** The part being dragged stays where it is. */
export function drop() {
  const state = editor.get();
  if (state.live) commit(drawn(state));
}

export const actions = {
  pick: (id, held = false) =>
    editor.set({ placing: id ? { id, at: null, turn: null, held } : null, selected: null }),
  select: (ref) => editor.set({ selected: ref, live: null }),
  cancel: () => {
    const { placing } = editor.get();
    editor.set(placing ? { placing: null } : { selected: null, live: null });
  },
  undo: () => travel(undone),
  redo: () => travel(redone),
  remove: () => {
    const { h, selected } = editor.get();
    if (selected && selected.kind !== "start") commit(removed(h.now, selected), null);
  },
  duplicate: () => {
    const { h, selected } = editor.get();
    if (selected) commit(...duplicated(h.now, selected));
  },
  /** Turn what is in hand, or selected, by some degrees. */
  turn: (deg) => {
    const { h, placing, grid } = editor.get();
    if (placing) {
      const now = newPart(h.now, placing.id, placing.at ?? [0, 0], grid, placing.turn);
      editor.set({ placing: { ...placing, turn: (now.yaw_deg ?? 0) + deg } });
    } else alter((part) => turnedPart(part, (part.yaw_deg ?? 0) + deg));
  },
  raise: (steps) => {
    const by = steps * (editor.get().grid || 0.05);
    alter((part, course) => raisedPart(part, heightOf(part) + by, course.room.size));
  },
  /** Move on the floor plan by steps North and East. */
  nudge: (north, east) => {
    const by = editor.get().grid || 0.05;
    alter((part, course) => {
      const [x, y] = placeOf(part);
      return movedPart(part, [x + north * by, y + east * by], course.room.size);
    });
  },
  /** The selected gate faces away from the one before it. */
  face: () => {
    const { selected } = editor.get();
    alter((part, course) => turnedPart(part, headingTo(course, placeOf(part), selected.index)));
  },
  order: (index, by) => commit(...reordered(editor.get().h.now, index, by)),
  grid: (grid) => editor.set({ grid }),
  view: (top = false) =>
    editor.set({ overview: { top, count: editor.get().overview.count + 1 } }),
  land: () => editor.set({ flight: null }),
  quiet: () => editor.set({ notice: null }),
  /** The teacher flies the course with drawn drones. */
  fly: async () => {
    const { h, flying, verdict } = editor.get();
    if (flying || !verdict || verdict.problems.length) return;
    editor.set({ flying: true, flight: null, placing: null });
    try {
      const { laps } = await ask("course:fly", { course: h.now });
      if (editor.get().h?.now === h.now) editor.set({ flight: { laps } });
    } catch (error) {
      editor.set({ notice: error.message });
    }
    editor.set({ flying: false });
  },
};

/** The file's text of the course as it is now (to save it, or to start one). */
export async function textNow() {
  const { h, comments, original, saved } = editor.get();
  if (original !== null && saved === JSON.stringify(h.now)) return original;
  return (await ask("course:judge", { course: h.now, comments })).text;
}
export const randomText = async () =>
  (await ask("course:random", { seed: Math.floor(Math.random() * 10000) })).text;
export const textOf = async (course) => (await ask("course:judge", { course })).text;
