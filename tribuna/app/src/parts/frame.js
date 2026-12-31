// A frame (phase 22b): plates of carbon cut as the real one's, arms, what holds the
// motors and the legs, from the catalogue (jineta/guarnes/look.py). Metres; made with
// z up from the middle of the plates and handed over in the drone's axes.

import * as THREE from "three";

import { CLOTH } from "./materials.js";
import { Pieces, TURN, bar, block, cable, circle, loft, rounded, sheet, slot } from "./shapes.js";

const mm = (v) => v / 1000;

/** A side's corners and the same on the other side, all round. */
const mirrored = (half) => [...half, ...half.map(([x, y, r]) => [x, -y, r]).reverse()];
const other = (points) => points.map(([x, y, ...rest]) => [x, -y, ...rest]);

/** The four triangles a cross leaves in a rectangle; `web`, how wide its bars are. */
export function truss([x, length, width, web]) {
  const long = Math.hypot(length, width);
  const [ax, ay] = [((web / 2) * long) / width, ((web / 2) * long) / length];
  const [l, w] = [length / 2, width / 2];
  const r = web / 2;
  return [
    [[x + ax, 0, r], [x + l, w - ay, r], [x + l, ay - w, r]],
    [[x - ax, 0, r], [x - l, ay - w, r], [x - l, w - ay, r]],
    [[x, ay, r], [x + l - ax, w, r], [x - l + ax, w, r]],
    [[x, -ay, r], [x - l + ax, -w, r], [x + l - ax, -w, r]],
  ];
}

/** Everything cut through a plate, as closed polygons. */
export function openings(plate, detail) {
  const steps = [1, 3, 5][detail];
  const cut = [
    ...plate.openings.map((half) => rounded(mirrored(half), steps)),
    ...plate.cuts.flatMap((half) => [rounded(half, steps), rounded(other(half), steps)]),
    ...plate.trusses.flatMap((t) => truss(t).map((triangle) => rounded(triangle, steps))),
  ];
  if (detail === 0) return cut;
  for (const [x0, y0, x1, y1, width] of plate.slots)
    for (const s of y0 || y1 ? [1, -1] : [1]) cut.push(slot([x0, s * y0], [x1, s * y1], width));
  if (detail === 2)
    for (const [x, y, d] of plate.holes) for (const s of y ? [1, -1] : [1]) cut.push(circle(x, s * y, d / 2, 14));
  return cut;
}

const clothed = ({ faces, edge }) => {
  const { uv } = faces.attributes;
  for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / CLOTH, uv.getY(i) / CLOTH);
  return { faces, edge };
};

/** How far from the middle a plate's outline is, half way between ahead and aside. */
function corner({ outline }) {
  const all = rounded(mirrored(outline), 2);
  let far = 0;
  all.forEach(([x, y], i) => {
    const [u, v] = all[(i + 1) % all.length];
    const [a, b] = [x - y, u - v]; // which side of the diagonal each end is
    if (a * b <= 0 && a !== b && x + u > 0) far = Math.max(far, Math.SQRT2 * (x + ((u - x) * a) / (a - b)));
  });
  return far;
}

/** An arm cut from a sheet, its motor at x = 0 and the drone's middle at -x: the head
 * with a slot for each screw, the waist and the root of the real one's plans. */
function flatArm(p, length, width, thickness, detail) {
  const half = [[6.9, 1e-3, 3], [16.4, 9.9, 4.4], [9.9, 16.4, 4.4], [0, 7.2, 3], [-4.2, 13, 3.2], [-10.8, 12.4, 5], [-24.5, 4.3, 18]].map((v) => v.map(mm));
  half.push([0.016 - length, width / 2, 0.012], [0.006 - length, width / 2, 0.003], [-length, 0.0022, 0.0015]);
  const cut = detail ? [circle(0, 0, 0.0035, 20)] : [];
  const diagonals = [1, 3, 5, 7].map((k) => (k * TURN) / 8);
  if (detail)
    for (const a of diagonals) cut.push(slot([0.0076 * Math.cos(a), 0.0076 * Math.sin(a)], [0.0098 * Math.cos(a), 0.0098 * Math.sin(a)], 0.0032));
  p.sheet(clothed(sheet(rounded(mirrored(half), [1, 3, 7][detail]), cut, thickness, detail ? 0.0003 : 0)), -thickness);
  if (detail === 2) for (const a of diagonals) p.screw(0.008 * Math.cos(a), 0.008 * Math.sin(a), 0.0003 - thickness, 0.0022, true);
  if (detail)
    for (const k of [-1, 0, 1])
      p.add("wire", cable([[-0.0075, 0.0018 * k, 0.0032], [-0.0115, 0.0022 * k, 0.003], [-0.0195, 0.0021 * k, 0.0009], [-length / 2, 0.0021 * k, 0.0009], [0.012 - length, 0.0021 * k, 0.0009]], 0.0009, detail), 1.2);
}

/** An arm of tube from the plates to under its motor (at x = 0, whose face is z = R),
 * and what holds the motor: a sleeve round the tube and a head under it. */
function tubeArm(p, { length, radius: R, mount, colour }, detail) {
  const back = mount.width / 2 - mount.length; // where the head starts
  const sides = [8, 20, 48][detail];
  p.add("carbon", bar([-length, 0, 0], [back + 0.004, 0, 0], R, sides, { cloth: CLOTH }), 1);
  const nylon = `nylon:${colour}`;
  const lid = 0.002;
  const shape = (grow) => {
    const w = mount.width / 2 + grow;
    const s = R + 0.003 + grow;
    return rounded(mirrored([[w, 0.42 * w, 0.004], [0.62 * w, w, 0.006], [-0.5 * w, w, 0.008], [Math.min(back + 0.006, -0.9 * w), s, 0.006], [back, s, 0.001]]), [1, 3, 6][detail]);
  };
  const head = sheet(shape(0), [], 2 * R - 0.001 - lid, detail ? 0.0004 : 0);
  p.sheet(head, 0.001 - R, [nylon, nylon]);
  // The motor stands on a lid with room for its bearing and its screws.
  const cut = detail ? [circle(0, 0, 0.004, 18), ...[1, 3, 5, 7].map((k) => circle(0.0106 * Math.cos((k * TURN) / 8), 0.0106 * Math.sin((k * TURN) / 8), 0.0016, 10))] : [];
  if (detail === 2 && mount.top === "carbon")
    for (const s of [-1, 1]) cut.push(slot([back + 0.012, s * 0.006], [-0.5 * mount.width, s * 0.006], 0.004));
  const top = sheet(shape(-0.0012), cut, lid, detail ? 0.0003 : 0);
  if (mount.top === "carbon") p.sheet(clothed(top), R - lid);
  else p.sheet(top, R - lid, ["nylon", "nylon"]);
  // The sleeve: round inside, eight flat sides outside.
  const ring = (x, q) => rounded([1, 3, 5, 7, 9, 11, 13, 15].map((k) => [(q * Math.cos((k * TURN) / 16)) / Math.cos(TURN / 16), (q * Math.sin((k * TURN) / 16)) / Math.cos(TURN / 16), 0.002]), detail === 2 ? 3 : 1).map(([y, z]) => [x, y, z]);
  const from = back - mount.sleeve;
  const q = Math.min(R + 0.003, R + 0.0029);
  p.add(nylon, loft([ring(from, q - 0.0012), ring(from + 0.0015, q), ring(back + 0.001, q)]));
  if (detail === 2) {
    for (const x of [from + 0.006, back - 0.006]) for (const s of [-1, 1]) p.screw(x, s * 0.42 * R, q - 0.0004, 0.0022);
    for (const [x, y] of [[0.3 * mount.width, 0.34 * mount.width], [-0.3 * mount.width, 0.38 * mount.width]])
      for (const s of [-1, 1]) p.screw(x, s * y, R - 0.0003, 0.002);
  }
}

/** A leg on one side (`s`): slanted from under the plates to the skid it stands on. */
function leg(p, { legs, floor, y, foam }, s, detail) {
  const [R, r] = [legs.diameter / 2, legs.skid_diameter / 2];
  const sides = [6, 14, 36][detail];
  const grip = foam ? r + 0.0035 : r + 0.003;
  const z = grip - legs.height;
  const [top, foot] = [[0, s * y, floor], [0, s * legs.half_track, z]];
  const mix = (t) => top.map((v, i) => v + (foot[i] - v) * t);
  p.add("carbon", bar(top, mix(0.98), R, sides, { cloth: CLOTH }), 1);
  const x = legs.skid / 2;
  p.add("carbon", bar([-x, foot[1], z], [x, foot[1], z], r, sides, { cloth: CLOTH }), 1);
  p.add("nylon", bar(mix(0.9), mix(0.99), R + 0.0025, sides), 1);
  p.add("nylon", bar([-0.018, foot[1], z], [0.018, foot[1], z], r + 0.003, sides), 1);
  p.add("nylon", bar(top, mix(0.11), R + 0.003, sides), 1);
  if (!detail) {
    if (foam) for (const e of [-1, 1]) p.add("foam", bar([e * 0.022, foot[1], z], [e * (x - 0.01), foot[1], z], grip, sides), 1);
    return;
  }
  p.add("nylon", block([-0.014, 0.014], [s * y - 0.012, s * y + 0.012], [floor - 0.005, floor], 0.004));
  for (const e of [-1, 1]) {
    p.add("nylon", bar([e * (x - 0.006), foot[1], z], [e * x, foot[1], z], r + 0.0015, sides), 1);
    if (!foam) continue;
    const [a, b] = [0.022, x - 0.01];
    p.add("foam", bar([e * a, foot[1], z], [e * b, foot[1], z], grip, sides), 1);
    const rings = detail === 2 ? 5 : 2;
    for (let k = 0; k <= rings; k++) {
      const at = a + ((b - a) * k) / rings;
      p.add(`foam:${foam}`, bar([e * (at - 0.0008), foot[1], z], [e * (at + 0.0008), foot[1], z], grip + 0.0003, sides), 1);
    }
  }
}

/** The battery's cage under a flat frame (phase 23): a printed box, open at its sides. */
function cage(p, [length, width, height], top, detail) {
  const [a, b, wall, bottom] = [length / 2, width / 2, 0.003, top - height];
  p.add("nylon", block([-a, a], [-b, b], [top - wall, top], detail ? 0.004 : 0));
  p.add("nylon", block([-a, a], [-b, b], [bottom, bottom + wall], detail ? 0.004 : 0));
  const along = detail ? [-1, -0.33, 0.33, 1] : [-1, 1];
  for (const x of along)
    for (const s of [-1, 1]) {
      const [cx, cy] = [x * (a - 0.005), s * (b - wall / 2)];
      p.add("nylon", block([cx - 0.005, cx + 0.005], [cy - wall / 2, cy + wall / 2], [bottom + wall, top - wall]));
    }
}

/** Where an arm's motor stands, how far from the middle and which way, z up. */
const spokes = (rotors) => rotors.map(({ at: [x, y] }) => ({ x, y: -y, far: Math.hypot(x, y), turn: Math.atan2(-y, x) }));

export function frame(look, rotors, detail = 2) {
  const p = new Pieces();
  const { plate, gap, arm, arm_height: level, root } = look; // root: where arms start
  const [, width, thick] = plate;
  const face = gap / 2; // the plates' middles are this far from it
  const bevel = detail === 2 ? 0.0002 : 0;
  const cut = (name) => {
    const shape = look.plates[name];
    return clothed(sheet(rounded(mirrored(shape.outline), [2, 4, 7][detail]), openings(shape, detail), thick, bevel));
  };
  const plates = look.plates;
  const made = (name) => (look.board === name ? ["board:101214", "gilt"] : undefined);

  if (look.flat) {
    const [armTop, armBottom] = [level + arm[1] / 2, level - arm[1] / 2];
    p.sheet(cut("top"), face - thick / 2, made("top"));
    p.sheet(cut("middle"), armTop, made("middle"));
    p.sheet(cut("bottom"), -face - thick / 2, made("bottom"));
    for (const { x, y, far, turn } of spokes(rotors)) p.at([x, y, armTop], turn, () => flatArm(p, far - root, look.arm_root, arm[1], detail));
    const [low, high] = [armTop + thick, face - thick / 2];
    for (const [x, y] of plates.top.holes)
      for (const s of [-1, 1]) {
        p.add("shell:3c4249", bar([x, s * y, x < 0 ? armBottom : low], [x, s * y, high], 0.0025, [5, 8, 14][detail]), 1);
        if (detail === 2) p.screw(x, s * y, face + thick / 2 - 0.0006, 0.0026);
      }
    if (look.cage) cage(p, look.cage, -face - thick / 2, detail);
    // The camera's two plates, in front, with their windows, where the top one goes.
    if (detail && plate[0] / 2 > 0.079) {
      const [a, b] = [0.0565, 0.079];
      const h = high - low;
      const windows = [
        [[a + 0.003, 0.0035, 0.001], [b - 0.004, 0.0035, 0.001], [a + 0.003, 0.42 * h, 0.001]],
        [[a + 0.004, h - 0.0035, 0.001], [b - 0.003, h - 0.0035, 0.001], [b - 0.003, 0.52 * h, 0.001]],
      ].map((w) => rounded(w, 3));
      for (const s of [-1, 1]) {
        const side = clothed(sheet([[a, 0], [b, 0], [b, h], [a, h]], windows, 0.002, bevel));
        const upright = new THREE.Matrix4().makeRotationX(Math.PI / 2).setPosition(0, s * 0.0125 + 0.001, low);
        for (const g of [side.faces, side.edge]) g.applyMatrix4(upright);
        p.sheet(side);
      }
    }
    return p.done();
  }

  p.sheet(cut("top"), face - thick / 2, made("top"));
  p.sheet(cut("bottom"), -face - thick / 2, made("bottom"));
  const R = arm[0] / 2;
  const far = Math.min(corner(plates.top), corner(plates.bottom));
  const inside = face - thick / 2;
  for (const { x, y, far: motor, turn } of spokes(rotors)) {
    const colour = x > 0 ? look.joints.front : look.joints.back;
    p.at([x, y, level], turn, () => tubeArm(p, { length: motor - root, radius: R, mount: look.mount, colour }, detail));
    // The joint: a block between the plates, its screws through them.
    p.at([0, 0, 0], turn, () => {
      const w = R + 0.008;
      p.add(`nylon:${colour}`, block([far - 0.03, far + 0.008], [-w, w], [-inside, inside], detail ? 0.004 : 0, 3));
      p.add(`nylon:${colour}`, bar([far + 0.006, 0, level], [far + 0.02, 0, level], R + 0.004, [8, 16, 32][detail]), 1);
      if (detail === 2)
        for (const a of [far - 0.024, far - 0.007])
          for (const s of [-1, 1]) {
            p.screw(a, s * (w - 0.004), inside + thick, 0.0026);
            p.screw(a, s * (w - 0.004), -inside - thick, 0.0026, true);
          }
    });
  }
  if (look.legs) {
    const y = Math.min(0.5 * look.legs.half_track, width / 2 - 0.016);
    for (const s of [-1, 1]) leg(p, { legs: look.legs, floor: -inside - thick, y, foam: look.foam }, s, detail);
  }
  return p.done();
}

