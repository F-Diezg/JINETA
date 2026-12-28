// The hangar's state and what can be done to it (phase 22), as the course editor's
// (editor/editor.js): the drone being built and its history, outside React. Every
// change goes one way: `commit` keeps it as a step that can be undone and asks
// Python to judge it (estribo/hangar.py); the answer brings the solids to draw, the
// numbers, the problems and the text of the drone's file, which goes into the
// document that Builder, Fly and a training share. While a part is dragged it is
// only `live`: judged too, so the numbers follow it, but not yet a step.

import { history, redone, step, undone } from "../editor/course.js";
import { createStore } from "../store.js";
import { SHELVES, carried, changed, chosen, copied, loaded, moved, unloaded } from "./recipe.js";

export const GRIDS = [0, 1, 5, 10]; // [mm]

const fresh = {
  h: null, // { name, recipe } and its history
  source: null, // the document's text this drone is
  original: null, // its text on disk, while nothing has changed it
  saved: null, // the drone on disk, as text
  comments: "", // the file's first comments, kept
  foreign: false, // the document is a drone that was not built here
  broken: null, // why the document's text cannot be shown
  byHand: [], // the file's sections that are not the parts'
  selected: null, // "battery", "load0"... , "frame" or "pair"
  live: null, // the drone while a part is dragged
  verdict: null, // Python's answer (estribo/hangar.py, judge)
  error: null, // or why there is none
  notice: null,
};
export const hangar = createStore({
  ...fresh,
  grid: 5, // [mm]
  parts: null, // the catalogue
  overview: { top: false, count: 0 }, // asks the camera for the whole drone
});

/** The drone as drawn now: with the part being dragged where it is. */
export const drawn = ({ h, live }) => live ?? h.now;

async function ask(action, arg = null) {
  const reply = await window.pywebview.api.call(action, arg);
  if (reply.error) throw new Error(reply.error);
  return reply;
}

let publish = () => {}; // the document's new text, to the page
let asked = 0; // the judgements asked for: only the last one's answer counts
let waiting = false; // a judgement of a part being dragged is on its way

export const connect = (toDocument) => (publish = toDocument);

export async function fetchParts() {
  if (!hangar.get().parts) hangar.set({ parts: await ask("hangar:parts") });
}

/** Show a document, unless it is the one being shown. */
export async function open(doc) {
  if (doc.text === hangar.get().source) {
    if (!doc.dirty && hangar.get().h) {
      hangar.set({ saved: JSON.stringify(hangar.get().h.now), original: doc.text });
    }
    return;
  }
  const turn = ++asked;
  const { count } = hangar.get().overview;
  const kept = { ...fresh, source: doc.text };
  try {
    const { recipe, name, comments, by_hand: byHand } = await ask("hangar:open", {
      text: doc.text,
    });
    if (turn !== asked) return;
    if (!recipe) return hangar.set({ ...kept, foreign: true });
    const now = { name, recipe };
    hangar.set({
      ...kept,
      comments,
      byHand,
      h: history(now),
      original: doc.dirty ? null : doc.text,
      saved: doc.dirty ? null : JSON.stringify(now),
      overview: { top: false, count: count + 1 },
    });
    return judge(false);
  } catch (error) {
    if (turn === asked) hangar.set({ ...kept, broken: error.message });
  }
}

/** The drone judged; `changed` (it is a new step): its text to the document. */
async function judge(isNew = true) {
  const turn = ++asked;
  const { h, comments } = hangar.get();
  try {
    const verdict = await ask("hangar:judge", { ...h.now, comments });
    if (turn !== asked) return;
    const { saved, original } = hangar.get();
    hangar.set({ verdict, error: null });
    if (isNew) {
      const clean = original !== null && saved === JSON.stringify(h.now);
      const source = clean ? original : verdict.text;
      hangar.set({ source });
      publish(source, !clean);
    }
  } catch (error) {
    if (turn === asked) hangar.set({ error: error.message });
  }
}

/** A new drone: one more step. */
export function commit(recipe, selected = hangar.get().selected, name = null) {
  const { h } = hangar.get();
  const next = step(h, { name: name ?? h.now.name, recipe });
  hangar.set({ h: next, live: null, selected });
  if (next !== h) return judge();
  return judge(false); // back where it was: the answers of the way are not its own
}

function travel(move) {
  const { h, selected } = hangar.get();
  const next = move(h);
  if (next === h) return;
  const still = !selected?.startsWith("load") || carried(next.now.recipe, selected);
  hangar.set({ h: next, live: null, selected: still ? selected : null });
  judge();
}

/** The selected part changed by `change(recipe, ref)`: shown (`live`) or kept. */
export function alter(change, live = false) {
  const { h, selected } = hangar.get();
  if (!carried(h.now.recipe, selected)) return;
  const recipe = change(h.now.recipe, selected);
  if (!live) return commit(recipe);
  hangar.set({ live: { ...h.now, recipe } });
  if (waiting) return;
  waiting = true;
  const turn = ++asked;
  ask("hangar:judge", hangar.get().live)
    .then((verdict) => {
      if (turn === asked && hangar.get().live) hangar.set({ verdict, error: null });
    })
    .catch(() => {}) // the step's own judgement will say it
    .finally(() => (waiting = false));
}

/** The part being dragged stays where it is. */
export function drop() {
  const { live } = hangar.get();
  if (live) commit(live.recipe);
}

/** Move the selected part to [forward, right] [m]. */
export function moveTo(at, live = false, free = false) {
  const { verdict, grid } = hangar.get();
  if (!verdict) return;
  alter((recipe, ref) => moved(recipe, ref, at, verdict.plate, free ? 0 : grid / 1000), live);
}

export const actions = {
  select: (selected) => hangar.set({ selected, live: null }),
  undo: () => travel(undone),
  redo: () => travel(redone),
  rename: (name) => commit(hangar.get().h.now.recipe, hangar.get().selected, name),
  /** A part of the catalogue: in place of the old one, or one more load. */
  choose: (group, part) => {
    const { recipe } = hangar.get().h.now;
    if (group === "loads") return commit(...loaded(recipe, part));
    const selected = { frames: "frame", pairs: "pair", batteries: "battery" }[group];
    commit(chosen(recipe, group, part.key), selected);
  },
  remove: () => {
    const { h, selected } = hangar.get();
    if (selected?.startsWith("load")) commit(unloaded(h.now.recipe, selected), null);
  },
  duplicate: () => {
    const { h, selected } = hangar.get();
    if (selected?.startsWith("load")) commit(...copied(h.now.recipe, selected));
  },
  /** To the other shelf. */
  flip: () =>
    alter((recipe, ref) => {
      const { shelf } = carried(recipe, ref);
      return changed(recipe, ref, { shelf: SHELVES.find((s) => s !== shelf) });
    }),
  nudge: (forward, right) => {
    const { h, selected, grid } = hangar.get();
    const part = carried(h.now.recipe, selected);
    const by = (grid || 1) / 1000;
    if (part) moveTo([part.forward + forward * by, part.right + right * by]);
  },
  grid: (grid) => hangar.set({ grid }),
  view: (top = false) =>
    hangar.set({ overview: { top, count: hangar.get().overview.count + 1 } }),
  quiet: () => hangar.set({ byHand: [], notice: null }),
};

/** The file's text of the drone as it is now, to save it. */
export async function textNow() {
  const { h, comments, original, saved } = hangar.get();
  if (original !== null && saved === JSON.stringify(h.now)) return original;
  return (await ask("hangar:judge", { ...h.now, comments })).text;
}

/** The text of a drone to start from. */
export const textOf = async ({ name, recipe }) =>
  (await ask("hangar:judge", { name: `My ${name}`, recipe })).text;
