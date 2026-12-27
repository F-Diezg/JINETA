// The course being drawn (phase 21): plain JavaScript with no three.js and no
// page, tested with node (tests/web/editor.test.mjs).
//
// A course is the contents of its file, as jineta.campo.course reads them:
//
//   { name, time_limit, room: { size }, start: { position, yaw_deg },
//     gates: [{ shape, center, yaw_deg, width, height | radius, thickness }],
//     obstacles: [{ shape: "box", center, size, yaw_deg } |
//                 { shape: "cylinder", base, radius, height }] }
//
// NED, like the simulator: x North, y East, z DOWN; a yaw is a heading, clockwise
// seen from above. No function changes the course it is given: each returns a new
// one, which is what makes undoing a matter of keeping the old ones (`History`).
//
// A part is named by { kind: "gate" | "obstacle" | "start", index }.

export const DEG = Math.PI / 180;
const GATE_HEIGHT = 1.5; // [m] of a new gate's centre above the floor

/** A number to a tenth of a millimetre: no 0.30000000000000004 in a file. */
export const tidy = (v) => Math.round(v * 1e4) / 1e4 + 0;

/** The nearest multiple of `step` (0: the number itself). */
export const snap = (v, step) => tidy(step > 0 ? Math.round(v / step) * step : v);

/** A heading in (-180, 180]. */
export function heading(deg) {
  const turned = ((deg % 360) + 360) % 360;
  return tidy(turned > 180 ? turned - 360 : turned);
}

const clamp = (v, low, high) => Math.min(Math.max(v, low), Math.max(low, high));

// ---- the parts to choose from -------------------------------------------------------

const rectangle = (width, height) => ({
  shape: "rectangle",
  center: [0, 0, -GATE_HEIGHT],
  yaw_deg: 0,
  width,
  height,
  thickness: 0.1,
});
const box = (length, width, height, bottom = 0) => ({
  shape: "box",
  center: [0, 0, tidy(-(bottom + height / 2))],
  size: [length, width, height],
  yaw_deg: 0,
});

/** Every part of the palette. `make(room)` gives it at the room's corner. */
export const PARTS = [
  { id: "square", name: "Square gate", kind: "gate", make: () => rectangle(1.6, 1.4) },
  {
    id: "round",
    name: "Round gate",
    kind: "gate",
    make: () => ({
      shape: "circle",
      center: [0, 0, -GATE_HEIGHT],
      yaw_deg: 0,
      radius: 0.8,
      thickness: 0.1,
    }),
  },
  { id: "small", name: "Small gate", kind: "gate", make: () => rectangle(1.2, 1.0) },
  { id: "wide", name: "Wide gate", kind: "gate", make: () => rectangle(2.6, 1.4) },
  { id: "crate", name: "Crate", kind: "obstacle", make: () => box(1, 1, 1) },
  {
    id: "column",
    name: "Column",
    kind: "obstacle",
    make: (room) => ({ shape: "cylinder", base: [0, 0, 0], radius: 0.3, height: room[2] }),
  },
  {
    id: "barrel",
    name: "Barrel",
    kind: "obstacle",
    make: () => ({ shape: "cylinder", base: [0, 0, 0], radius: 0.4, height: 1.1 }),
  },
  { id: "wall", name: "Wall", kind: "obstacle", make: (room) => box(0.2, 3, room[2]) },
  { id: "fence", name: "Low wall", kind: "obstacle", make: () => box(0.2, 3, 1.2) },
  { id: "beam", name: "Beam", kind: "obstacle", make: () => box(0.3, 3, 0.3, 2) },
];

/** An empty hall to start from. */
export const EMPTY = {
  name: "My course",
  time_limit: 30,
  room: { size: [14, 9, 4] },
  start: { position: [1.5, 4.5], yaw_deg: 0 },
  gates: [],
  obstacles: [],
};

// ---- reading and changing a part ------------------------------------------------------

const LIST = { gate: "gates", obstacle: "obstacles" };

/** The part a name stands for (null if it is not there). */
export function partOf(course, ref) {
  if (!ref) return null;
  if (ref.kind === "start") return course.start;
  return course[LIST[ref.kind]]?.[ref.index] ?? null;
}

/** The course with one part changed. */
export function withPart(course, ref, part) {
  if (ref.kind === "start") return { ...course, start: part };
  const list = course[LIST[ref.kind]].slice();
  list[ref.index] = part;
  return { ...course, [LIST[ref.kind]]: list };
}

const anchor = (part) => (part.center ? "center" : part.base ? "base" : "position");

/** Where a part is on the floor, [x, y]. */
export const placeOf = (part) => part[anchor(part)].slice(0, 2);

/** How high a part's lowest and highest points are above the floor [m]. */
export function heights(part) {
  if (part.base) return [0 - part.base[2], 0 - part.base[2] + part.height];
  if (part.size) return [-part.center[2] - part.size[2] / 2, -part.center[2] + part.size[2] / 2];
  if (!part.center) return [0, 0];
  const half = (part.radius ?? part.height / 2) + part.thickness;
  return [-part.center[2] - half, -part.center[2] + half];
}

/** The middle of a part in space, NED: what it turns about on the screen. */
export function middleOf(part) {
  const [x, y] = placeOf(part);
  const [low, high] = heights(part);
  return [x, y, -(low + high) / 2];
}

/** How far a gate's centre must stay from the walls, the floor and the ceiling
 * [m], to the centimetre above (the simulator's rule: the frame's farthest point
 * from its centre, whatever the heading); 0 for anything else. */
export function margin(part) {
  if (!part.thickness) return 0;
  const t = part.thickness;
  const reach = part.radius ? part.radius + t : Math.hypot(part.width / 2 + t, part.height / 2 + t);
  return Math.ceil(reach * 100 - 1e-6) / 100;
}

/** A part moved on the floor plan to [x, y], kept where the room allows it. */
export function movedPart(part, [x, y], room, step = 0) {
  const key = anchor(part);
  const m = margin(part);
  const at = [
    tidy(clamp(snap(x, step), m, room[0] - m)),
    tidy(clamp(snap(y, step), m, room[1] - m)),
    ...part[key].slice(2),
  ];
  return { ...part, [key]: at };
}

/** What a part's height is measured to: a gate's centre, anything else's
 * bottom, above the floor [m]. */
export const heightOf = (part) => tidy(part.thickness ? -part.center[2] : heights(part)[0]);

/** A part at a height above the floor (`heightOf`), kept between the floor and
 * the ceiling (the start stands on the floor). */
export function raisedPart(part, height, room, step = 0) {
  if (part.position) return part;
  const key = anchor(part);
  const [low, high] = heights(part);
  const m = margin(part);
  const most = part.thickness ? room[2] - m : room[2] - (high - low);
  const at = part[key].slice();
  at[2] = tidy(at[2] + heightOf(part) - clamp(snap(height, step), m, most));
  return { ...part, [key]: at };
}

/** A part turned to a heading [deg] (a column has none). */
export function turnedPart(part, deg, step = 0) {
  if (part.base) return part;
  return { ...part, yaw_deg: heading(snap(deg, step)) };
}

// ---- adding, copying, removing, ordering -----------------------------------------------

/** The heading a new gate at [x, y] is flown through with: straight on from the
 * gate before it (or the start), to the nearest 15 degrees. */
export function headingTo(course, [x, y], index = course.gates.length) {
  const before = index > 0 ? course.gates[index - 1] : course.start;
  const [x0, y0] = placeOf(before);
  if (Math.hypot(x - x0, y - y0) < 1e-6) return before.yaw_deg;
  return heading(snap(Math.atan2(y - y0, x - x0) / DEG, 15));
}

/** A palette's part at [x, y], as it would be placed. */
export function newPart(course, id, at, step = 0, turn = null) {
  const { kind, make } = PARTS.find((p) => p.id === id);
  const room = course.room.size;
  const made = make(room);
  // A gate too tall for its usual height goes as low as the room allows.
  const part = raisedPart(movedPart(made, at, room, step), heightOf(made), room);
  if (turn !== null) return turnedPart(part, turn);
  return kind === "gate" ? turnedPart(part, headingTo(course, placeOf(part))) : part;
}

/** The course with a part added at the end of its list: [course, its name]. */
export function added(course, kind, part) {
  const list = LIST[kind];
  return [
    { ...course, [list]: [...course[list], part] },
    { kind, index: course[list].length },
  ];
}

/** A copy of a part one metre further on, inside the room: [course, its name]. */
export function duplicated(course, ref) {
  if (ref.kind === "start") return [course, ref];
  const part = partOf(course, ref);
  const yaw = (part.yaw_deg ?? 0) * DEG;
  // A gate's copy goes past it (a frame needs its way clear), an obstacle's beside.
  const reach = ref.kind === "gate" ? 2 : 1 + (part.size?.[1] ?? 2 * part.radius) / 2;
  const [n, u] = ref.kind === "gate" ? [reach, 0] : [0, reach];
  const [x, y] = placeOf(part);
  const { size } = course.room;
  const to = (s) => [
    x + s * (n * Math.cos(yaw) - u * Math.sin(yaw)),
    y + s * (n * Math.sin(yaw) + u * Math.cos(yaw)),
  ];
  const inside = ([a, b]) => a >= 0 && b >= 0 && a <= size[0] && b <= size[1];
  return added(course, ref.kind, movedPart(part, inside(to(1)) ? to(1) : to(-1), size));
}

/** The course without a part (the start stays). */
export function removed(course, ref) {
  if (ref.kind === "start") return course;
  const list = LIST[ref.kind];
  return { ...course, [list]: course[list].filter((_, k) => k !== ref.index) };
}

/** A gate flown earlier (by = -1) or later (+1): [course, its new name]. */
export function reordered(course, index, by) {
  const to = index + by;
  if (to < 0 || to >= course.gates.length) return [course, { kind: "gate", index }];
  const gates = course.gates.slice();
  [gates[index], gates[to]] = [gates[to], gates[index]];
  return [{ ...course, gates }, { kind: "gate", index: to }];
}

// ---- undo and redo ----------------------------------------------------------------------

export const KEPT = 200; // steps that can be undone

/** The course now, those before it and those undone. */
export const history = (course) => ({ past: [], now: course, future: [] });

/** One more step (none if nothing changed). */
export function step(h, course) {
  if (JSON.stringify(course) === JSON.stringify(h.now)) return h;
  return { past: [...h.past, h.now].slice(-KEPT), now: course, future: [] };
}

export function undone(h) {
  if (!h.past.length) return h;
  return { past: h.past.slice(0, -1), now: h.past.at(-1), future: [h.now, ...h.future] };
}

export function redone(h) {
  if (!h.future.length) return h;
  return { past: [...h.past, h.now], now: h.future[0], future: h.future.slice(1) };
}

// ---- drawing: the solids of a part --------------------------------------------------------

/** The simple solids that draw a part, in its own axes (origin at its centre or
 * base, x along its heading, y to its right, z down), as `tribuna.geometry` and
 * the collision model have them: { box: [sx, sy, sz], at } or
 * { ring: [radius, tube], at } or { column: [radius, height], at }. */
export function solids(part) {
  if (part.shape === "box") return [{ box: part.size, at: [0, 0, 0] }];
  if (part.shape === "cylinder") {
    return [{ column: [part.radius, part.height], at: [0, 0, -part.height / 2] }];
  }
  const t = part.thickness;
  if (part.shape === "circle") return [{ ring: [part.radius + t / 2, t / 2], at: [0, 0, 0] }];
  const { width: w, height: h } = part;
  return [
    { box: [t, w + 2 * t, t], at: [0, 0, -(h + t) / 2] },
    { box: [t, w + 2 * t, t], at: [0, 0, (h + t) / 2] },
    { box: [t, t, h], at: [0, -(w + t) / 2, 0] },
    { box: [t, t, h], at: [0, (w + t) / 2, 0] },
  ];
}

// ---- words ---------------------------------------------------------------------------------

/** What an obstacle or a gate is called on the page. */
export function nameOf(course, ref) {
  if (!ref) return "Room";
  if (ref.kind === "start") return "Start";
  const part = partOf(course, ref);
  if (ref.kind === "gate") return `Gate ${ref.index + 1}`;
  return `${part?.shape === "cylinder" ? "Column" : "Box"} ${ref.index + 1}`;
}

/** A problem as the simulator says it ("gates[1]: obstacles[0] is in its way
 * (...)"): the parts it is about, and the words with their names. */
export function problem(course, text) {
  const refs = [];
  const words = text
    .replace(/ \(NED: .*\)$/, "")
    .replace(/(gates|obstacles)\[(\d+)\]/g, (_, list, index) => {
      const ref = { kind: list === "gates" ? "gate" : "obstacle", index: Number(index) };
      refs.push(ref);
      return nameOf(course, ref);
    })
    .replace(/^start(\.position)?:/, () => {
      refs.unshift({ kind: "start", index: 0 });
      return "Start:";
    })
    .replace("the frame does not fit in the room", "too close to a wall, the floor or the ceiling")
    .replace("gates: must be a list of at least one gate", "Add a gate to fly through.");
  return { refs, words };
}

export const same = (a, b) => Boolean(a && b) && a.kind === b.kind && a.index === b.index;
