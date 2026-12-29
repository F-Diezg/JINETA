// What a drone carries (phase 22b): battery, autopilot, speed controllers, computer
// and a load of one's own, each inside the size the physics has for it (a battery's
// wires come out of it). Metres; made with z up from its middle, handed over in the
// drone's axes, x forward.

import * as THREE from "three";

import { Pieces, TURN, block, cable, circle, loft, rounded, sheet, turned } from "./shapes.js";

const half = (size) => size.map((v) => v / 2);

/** A face with a picture on it: from a corner, along two sides. */
function face(corner, across, up) {
  const at = (s, t) => corner.map((v, i) => v + s * across[i] + t * up[i]);
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute([at(0, 0), at(1, 0), at(1, 1), at(0, 0), at(1, 1), at(0, 1)].flat(), 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1], 2));
  return g;
}

/** A pack in its wrap, with what it is on its sides, its leads and their connector. */
export function battery({ size, label }, detail = 2) {
  const p = new Pieces();
  const [a, b, c] = half(size);
  if (detail === 0) return p.add("wrap", block([-a, a], [-b, b], [-c, c])).done();
  const e = 0.0002; // the label is on the size's faces, the wrap a hair inside
  const round = 0.12 * Math.min(size[1], size[2]);
  const ring = (x, k) => rounded([[b - e, -c + e, round], [b - e, c - e, round], [e - b, c - e, round], [e - b, -c + e, round]], detail === 2 ? 6 : 2).map(([y, z]) => [x, k * y, k * z]);
  p.add("wrap", loft([ring(-a, 0.9), ring(-a + 0.0025, 1), ring(a - 0.0025, 1), ring(a, 0.9)]), 0.8);
  // Written where there is most room: along the sides, and on top.
  const long = 0.84 * size[0];
  const tall = Math.min(0.62 * size[2], long * 0.3125);
  const wide = Math.min(0.66 * size[1], long * 0.3125);
  const name = `label:${label}`;
  p.add(name, face([long / 2, b, -tall / 2], [-long, 0, 0], [0, 0, tall]));
  p.add(name, face([-long / 2, -b, -tall / 2], [long, 0, 0], [0, 0, tall]));
  p.add(name, face([-long / 2, -wide / 2, c], [long, 0, 0], [0, wide, 0]));
  p.add(name, face([-long / 2, wide / 2, -c], [long, 0, 0], [0, -wide, 0]));
  // The leads, behind.
  const lead = size[0] > 0.1 ? 0.0021 : 0.0018;
  const [y, z] = [0.4 * b, 0.25 * c];
  const end = -a - 0.026;
  for (const [s, wire] of [[1, "wire:a82a22"], [-1, "wire"]])
    p.add(wire, cable([[0.004 - a, s * 0.25 * b, z], [-a - 0.008, s * 0.3 * b, z], [-a - 0.018, y + s * 0.0038, z], [end, y + s * 0.0038, z]], lead, detail), 1.2);
  p.add("plastic:b98a1c", block([end - 0.016, end + 0.003], [y - 0.008, y + 0.008], [z - 0.004, z + 0.004], 0.0015));
  if (detail === 2) {
    for (const k of [-1.5, -0.5, 0.5, 1.5]) p.add("wire", cable([[0.004 - a, -0.5 * b + 0.0014 * k, 0.6 * c], [-a - 0.006, -0.5 * b + 0.0014 * k, 0.6 * c], [-a - 0.014, -0.55 * b + 0.0014 * k, 0.5 * c]], 0.0006, 1), 1.2);
    p.add("plastic:a9abac", block([-a - 0.021, -a - 0.013], [-0.55 * b - 0.0045, -0.55 * b + 0.0045], [0.5 * c - 0.002, 0.5 * c + 0.002]));
  }
  return p.done();
}

/** An autopilot in its case, a row of plugs at each end. */
export function autopilot({ size }, detail = 2) {
  const p = new Pieces();
  const [a, b, c] = half(size);
  if (detail === 0) return p.add("plastic", block([-a, a], [-b, b], [-c, c])).done();
  p.add("plastic", block([0.0015 - a, a - 0.0015], [-b, b], [-c, 0.2 * c], 0.002));
  p.add("plastic:3a3f45", block([0.004 - a, a - 0.004], [0.0015 - b, b - 0.0015], [0.2 * c, c - 0.0003], 0.003));
  if (detail < 2) return p.done();
  for (const s of [-1, 1])
    for (let k = -2; k <= 2; k++) {
      const x = s > 0 ? [a - 0.006, a] : [-a, 0.006 - a];
      p.add("plastic:a2a5a7", block(x, [k * 0.0068 - 0.0027, k * 0.0068 + 0.0027], [-0.55 * c, 0]));
      p.add("chip", block(s > 0 ? [a - 0.002, a + 0.00005] : [-a - 0.00005, 0.002 - a], [k * 0.0068 - 0.002, k * 0.0068 + 0.002], [-0.45 * c, -0.1 * c]));
    }
  // Which way is forward.
  const arrow = sheet([[0.42 * a, 0], [-0.1 * a, 0.3 * b], [0.02 * a, 0], [-0.1 * a, -0.3 * b]], [], 0.0003);
  p.sheet(arrow, c - 0.0003, ["plastic:a2a5a7", "plastic:a2a5a7"]);
  return p.done();
}

/** The four speed controllers on one board. */
export function controllers({ size }, detail = 2) {
  const p = new Pieces();
  const [a, b, c] = half(size);
  if (detail === 0) return p.add("board", block([-a, a], [-b, b], [-c, c])).done();
  p.add("board", block([-a, a], [-b, b], [-0.0008, 0.0008], 0.003));
  for (const s of [-1, 1])
    for (let k = 0; k < 6; k++) {
      const x = (k - 2.5) * 0.3 * a;
      p.add("chip", block([x - 0.0024, x + 0.0024], [s * 0.62 * b - 0.0027, s * 0.62 * b + 0.0027], [0.0008, 0.0018]));
      p.add("chip", block([x - 0.0024, x + 0.0024], [s * 0.62 * b - 0.0027, s * 0.62 * b + 0.0027], [-c, -0.0008]));
      if (detail === 2) p.add("gilt", block([x - 0.0016, x + 0.0016], [s * (b - 0.0012) - 0.0011, s * (b - 0.0012) + 0.0011], [0.0008, 0.0011]));
    }
  p.add("chip", block([-0.0045, 0.0045], [-0.0045, 0.0045], [0.0008, 0.002]));
  p.add("plastic:a2a5a7", block([-a, 0.005 - a], [-0.0055, 0.0055], [0.0008, c]));
  return p.done();
}

/** A computer: its board, its plugs along one side and the module under its fins. */
export function computer({ size }, detail = 2) {
  const p = new Pieces();
  const [a, b, c] = half(size);
  if (detail === 0) {
    p.add("board", block([-a, a], [-b, b], [-c, -0.6 * c]));
    return p.add("fins", block([-0.62 * a, 0.5 * a], [-0.5 * b, 0.62 * b], [-0.6 * c, c])).done();
  }
  const top = -c + 0.0036;
  p.add("board", block([-a, a], [-b, b], [-c + 0.002, top], 0.003));
  for (const x of [-1, 1]) for (const y of [-1, 1]) p.add("steel", turned([[0, -c], [0.002, -c], [0.002, 0.002 - c], [0, 0.002 - c]], 10).translate(x * (a - 0.004), y * (b - 0.004), 0));
  // The module and its heat sink: fins across, and a fan let into them.
  const [x0, x1, y0, y1] = [-0.62 * a, 0.5 * a, -0.5 * b, 0.62 * b];
  p.add("board:123524", block([x0, x1], [y0, y1], [top + 0.003, top + 0.0045]));
  const deck = top + 0.0075;
  p.add("fins", block([x0, x1], [y0, y1], [top + 0.0045, deck]));
  const [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const R = 0.42 * Math.min(x1 - x0, y1 - y0);
  const count = detail === 2 ? 22 : 9;
  for (let k = 0; k <= count; k++) {
    const x = x0 + ((x1 - x0) * k) / count;
    const w = 0.0005;
    const gone = Math.sqrt(Math.max(R * R - (x - cx) ** 2, 0)); // the fan's place
    const at = [Math.min(Math.max(x, x0 + w), x1 - w) - w, Math.min(Math.max(x, x0 + w), x1 - w) + w];
    for (const [from, to] of gone ? [[y0, cy - gone], [cy + gone, y1]] : [[y0, y1]])
      if (to - from > 0.0005) p.add("fins", block(at, [from, to], [deck, c]));
  }
  p.add("plastic", turned([[0.93 * R, deck], [0.99 * R, deck], [0.99 * R, c], [0.93 * R, c]], detail === 2 ? 48 : 20).translate(cx, cy, 0));
  p.add("plastic", turned([[0, deck], [0.32 * R, deck], [0.32 * R, c - 0.0006], [0, c - 0.0006]], 24).translate(cx, cy, 0));
  for (let k = 0; k < 9; k++) {
    const vane = loft([0.3, 0.6, 0.9].map((t) => {
      const w = 0.0045 + 0.004 * t;
      return [[t * R, -w / 2, deck + 0.0008], [t * R, w / 2, c - 0.0018], [t * R, w / 2, c - 0.0012], [t * R, -w / 2, deck + 0.0016]];
    }));
    p.add("plastic", vane.rotateZ((k * TURN) / 9).translate(cx, cy, 0));
  }
  // Plugs on its right side: power, video, four USB and network.
  const plug = (x, w, h, name) => p.add(name, block([x - w / 2, x + w / 2], [-b, 0.014 - b], [top, Math.min(top + h, c)]));
  plug(-0.8 * a, 0.009, 0.011, "plastic");
  plug(-0.5 * a, 0.017, 0.006, "steel");
  plug(-0.08 * a, 0.014, 0.0155, "steel");
  plug(0.27 * a, 0.014, 0.0155, "steel");
  plug(0.65 * a, 0.0165, 0.0135, "steel");
  if (detail === 2) for (const x of [-0.08 * a, 0.27 * a]) for (const z of [0.0042, 0.0112]) p.add("chip", block([x - 0.0058, x + 0.0058], [-b - 0.00005, 0.001 - b], [top + z - 0.0024, top + z + 0.0024]));
  return p.done();
}

/** A load of one's own: a box with a lid and a screw at each corner. */
export function box({ size }, detail = 2) {
  const p = new Pieces();
  const [a, b, c] = half(size);
  const round = 0.12 * Math.min(size[0], size[1]);
  if (detail === 0) return p.add("case", block([-a, a], [-b, b], [-c, c])).done();
  p.add("case", block([-a, a], [-b, b], [-c, 0.62 * c], round, 5));
  p.add("case:b1a897", block([-a, a], [-b, b], [0.66 * c, c], round, 5));
  p.add("chip", block([0.0006 - a, a - 0.0006], [0.0006 - b, b - 0.0006], [0.6 * c, 0.7 * c], round, 5));
  if (detail === 2 && Math.min(a, b) > 0.008)
    for (const x of [-1, 1]) for (const y of [-1, 1]) {
      const at = [x * (a - 0.9 * round - 0.001), y * (b - 0.9 * round - 0.001)];
      p.add("screw", sheet(circle(...at, 0.0014, 12), [], 0.0002).faces.translate(0, 0, c - 0.00015));
    }
  return p.done();
}
