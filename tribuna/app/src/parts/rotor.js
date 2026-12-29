// A motor and its propeller (phase 22b), from the sizes of the catalogue
// (jineta/guarnes/look.py says what each is). Metres; made with z up from the face the
// motor stands on, or from the propeller's middle, and handed over in the drone's axes.
//
// `detail`: 2 for a drone looked at closely, 1 for a few, 0 for many.

import * as THREE from "three";

import { CLOTH } from "./materials.js";
import { Pieces, TURN, circle, loft, rounded, sheet, turned } from "./shapes.js";

const { lerp } = THREE.MathUtils;
const spun = (g, angle) => g.clone().rotateZ(angle);
const THREAD = 0.0008; // [m] between two turns of an M5 or M6's

/** An outrunner: the outside turns. { base, bell }: what stays and what turns. */
export function motor(spec, detail = 2) {
  const { diameter, height, body, stator, poles, shaft, spokes, shell, ring } = spec;
  const [base, bell] = [new Pieces(), new Pieces()];
  const metal = `shell:${shell}`;
  const steel = `ring:${ring}`;
  const R = diameter / 2;
  const round = [12, 32, 72][detail];
  const foot = Math.min(0.17 * body, 0.0045); // the mount
  const skirt = foot + 0.05 * body; // the bell starts higher: it must not rub
  const brim = body - Math.min(0.22 * body, 0.0055); // the top of the steel ring
  const wall = Math.min(0.055 * diameter, 0.0018);
  const r = shaft / 2;

  if (detail === 0) {
    base.add(metal, turned([[0, 0], [0.62 * R, 0], [0.62 * R, skirt], [0, skirt]], round));
    bell.add(steel, turned([[0, skirt], [R, skirt], [R, brim], [0, brim]], round));
    bell.add(metal, turned([[0, brim], [0.96 * R, brim], [0.45 * R, body], [0, body]], round));
    return { base: base.done(), bell: bell.done() };
  }

  // The mount: four lobes with a screw each, or a disc with windows.
  const e = 0.0003;
  if (spec.base === "lobes") {
    const bolt = Math.min(0.29 * diameter, 0.0095);
    const lobe = 0.0033;
    const corners = [];
    for (let k = 0; k < 4; k++) {
      const a = (k * TURN) / 4 + TURN / 8;
      for (const [x, y, q] of [[0.2 * diameter, -lobe, 0.002], [bolt + lobe, -lobe, lobe], [bolt + lobe, lobe, lobe], [0.2 * diameter, lobe, 0.002]])
        corners.push([x * Math.cos(a) - y * Math.sin(a), x * Math.sin(a) + y * Math.cos(a), q]);
    }
    base.sheet(sheet(rounded(corners, detail === 2 ? 6 : 3), [], foot, e), 0, [metal, metal]);
  } else {
    const windows = [];
    for (let k = 0; k < 4; k++) {
      const a = (k * TURN) / 4;
      const arc = (q, from, to) => Array.from({ length: 5 }, (_, i) => [q * Math.cos(a + lerp(from, to, i / 4)), q * Math.sin(a + lerp(from, to, i / 4))]);
      windows.push([...arc(0.42 * R, 0.4, -0.4), ...arc(0.72 * R, -0.45, 0.45)]);
    }
    base.sheet(sheet(circle(0, 0, 0.9 * R, round), windows, foot, e), 0, [metal, metal]);
  }
  const core = Math.max(0.17 * diameter, r + 0.0018);
  base.add(metal, turned([[r + 0.0006, foot / 2], [core, foot / 2], [core, 0.9 * brim], [r + 0.0006, 0.9 * brim]], round / 2));

  // The stator: teeth of steel sheet, each with its coil, inside the ring.
  const S = Math.min(stator[0] / 2, R - wall - 0.0022);
  const tall = Math.min(stator[1], 0.72 * (brim - skirt));
  const low = (skirt + brim) / 2 - tall / 2;
  const pitch = TURN / poles[0];
  if (detail === 2) {
    const shoe = turned([[S - 0.0011, low], [S, low], [S, low + tall], [S - 0.0011, low + tall]], 5, { from: -0.42 * pitch, to: 0.42 * pitch });
    const [inner, outer] = [core + 0.0004, S - 0.0012];
    // A rounded box round its tooth, as wide as the gap to the next allows.
    const rings = Array.from({ length: 7 }, (_, i) => {
      const t = i / 6;
      const at = lerp(inner, outer, t);
      const bulge = 0.75 + 0.25 * Math.sqrt(Math.sin(Math.PI * (0.08 + 0.84 * t)));
      const w = Math.min(at * Math.tan(pitch / 2) - 0.00012, 0.004) * bulge;
      const h = tall / 2 + 0.0011 * bulge;
      const c = 0.6 * Math.min(w, h);
      const out = [];
      for (const [sy, sz, q] of [[1, 1, 0], [-1, 1, 1], [-1, -1, 2], [1, -1, 3]])
        for (let k = 0; k <= 3; k++) {
          const a = ((q + k / 3) * TURN) / 4;
          out.push([at, sy * (w - c) + c * Math.cos(a), low + tall / 2 + sz * (h - c) + c * Math.sin(a)]);
        }
      return out;
    });
    const winding = loft(rings, { repeat: [Math.round((outer - inner) / 0.00065), 1] });
    for (let k = 0; k < poles[0]; k++) base.add("stator", spun(shoe, k * pitch)).add("copper", spun(winding, k * pitch), 1);
  } else {
    base.add("copper", turned([[core, low - 0.001], [S, low - 0.001], [S, low + tall + 0.001], [core, low + tall + 0.001]], round));
  }

  // The bell: its ring, the magnets inside, and the cap with windows between spokes.
  bell.add(steel, turned([[R - wall, skirt], [R - e, skirt], [R, skirt + e], [R, brim], [R - wall, brim]], round));
  if (detail === 2) {
    const one = (0.43 * TURN) / poles[1];
    const magnet = turned([[R - wall - 0.0016, skirt + 0.0006], [R - wall, skirt + 0.0006], [R - wall, brim - 0.0006], [R - wall - 0.0016, brim - 0.0006]], 4, { from: -one, to: one });
    for (let k = 0; k < poles[1]; k++) bell.add("magnet", spun(magnet, (k * TURN) / poles[1]));
  }
  const lip = 0.55 * (body - brim);
  bell.add(metal, turned([[R - 1.9 * wall, brim], [R, brim], [R, brim + 0.25 * lip], [R - 0.7 * wall, brim + lip], [R - 1.9 * wall, brim + lip]], round));
  // A propeller held by a plate needs a hub as wide as the plate.
  const hub = Math.max(core, spec.base === "disc" && shaft < 0.005 ? 0.009 : 0);
  bell.add(metal, turned([[r, brim - 0.001], [hub, brim - 0.001], [hub, body - e], [hub - e, body], [r, body]], round / 2));
  const n = detail === 2 ? 8 : 3;
  const rings = Array.from({ length: n + 1 }, (_, i) => {
    const t = i / n;
    const x = lerp(hub - 0.0004, R - 1.5 * wall, t);
    const half = Math.min(0.052 * diameter, 0.0019) * (6 / spokes) ** 0.5 * (0.62 + 0.5 * (2 * t - 0.85) ** 2); // waisted
    const top = lerp(body - 0.0002, brim + lip - 0.0001, t);
    const bottom = top - lerp(0.0032, 0.002, t);
    const c = 0.3 * half;
    return [[x, -half, bottom], [x, half, bottom], [x, half, top - c], [x, half - c, top], [x, c - half, top], [x, -half, top - c]];
  });
  const spoke = loft(rings);
  for (let k = 0; k < spokes; k++) bell.add(metal, spun(spoke, (k * TURN) / spokes), 0.5);

  // The shaft: a racing motor's height holds it, plain and then threaded; on the
  // others it is a stub inside the propeller's hub.
  const end = Math.max(height, body + 0.004);
  const plain = Math.min(body + 0.005, end - 0.0006);
  const profile = [[0, foot], [r, foot], [r, plain]];
  if (detail === 2) for (let z = plain; z < end - THREAD - 0.0002; z += THREAD) profile.push([r - 0.00045, z + THREAD / 2], [r, z + THREAD]);
  profile.push([r - 0.0005, end], [0, end]);
  bell.add("steel", turned(profile, round / 3), 0.4);
  return { base: base.done(), bell: bell.done() };
}

/** How far a blade is turned from flat at a radius [rad]. It advances `pitch` in a
 * turn, as a screw's thread: tan = pitch / (2 pi r). */
export const twist = (pitch, r) => Math.atan2(pitch, TURN * r);

const smooth = (t) => t * t * (3 - 2 * t);

/** The height a blade and its hub may take [m]: the physics' disc. */
export const TALL = 0.008;

/** Blades of a NACA section, twisted, as `spin` turns them: +1 is counter-clockwise
 * seen from above. With what holds it: a nut, a cap or a plate, silver on the ones
 * that turn counter-clockwise and black on the others, as Holybro and DJI mark them. */
export function propeller(spec, spin, detail = 2) {
  const { diameter, pitch, blades, chord, fix, colour } = spec;
  const carbon = spec.made === "carbon";
  const p = new Pieces();
  const name = carbon ? "carbon" : `blade:${colour}`;
  const R = diameter / 2;
  const hub = fix === "plate" ? 0.01 : Math.max(0.0065, 0.07 * Math.min(R, 0.13));
  const h = (carbon ? 0.24 : 0.39) * TALL; // half the hub's height
  const [stations, side] = [[6, 3], [16, 7], [44, 14]][detail];
  const rings = [];
  for (let i = 0; i <= stations; i++) {
    const t = i / stations;
    const x = 0.35 * t + 0.65 * Math.sin((t * Math.PI) / 2); // closer at the tip
    const r = lerp(0.82 * hub, R, x);
    const s = r / R;
    const angle = twist(pitch, r);
    // Narrow at the hub, widest at 0.4 of the radius, rounded at the tip.
    const plan = s < 0.4 ? 0.5 + 0.5 * Math.sin((Math.PI * s) / 0.8) ** 0.8 : 1 - 0.36 * smooth((s - 0.4) / 0.6);
    const tip = Math.sqrt(Math.max(1 - Math.max((s - 0.86) / 0.14, 0) ** 2.4, 0.006));
    const wide = chord * R * plan * tip;
    const room = (0.82 * TALL) / Math.sin(angle); // a steep blade must fit the disc
    const c = wide * (1 + (wide / room) ** 6) ** (-1 / 6);
    const thick = carbon ? lerp(0.13, 0.06, Math.min(s / 0.8, 1)) : lerp(0.23, 0.09, Math.min(s / 0.8, 1));
    const sweep = 0.2 * R * Math.max(s - 0.55, 0) ** 2; // the tip leans back
    const ring = [];
    const point = (q, up) => {
      // NACA four-digit: cambered 5 % at 0.4 of its chord, on the cylinder of radius r.
      const half = 5 * thick * (0.2969 * Math.sqrt(q) - 0.126 * q - 0.3516 * q * q + 0.2843 * q ** 3 - 0.1036 * q ** 4);
      const camber = q < 0.4 ? (0.05 / 0.16) * (0.8 * q - q * q) : (0.05 / 0.36) * (0.2 + 0.8 * q - q * q);
      const ahead = (0.38 - q) * c; // towards the leading edge
      const above = (camber - 0.03 + up * Math.max(half, 0.012)) * c;
      const y = ahead * Math.cos(angle) - above * Math.sin(angle) - sweep;
      ring.push([Math.sqrt(Math.max(r * r - y * y, 0)), spin * y, ahead * Math.sin(angle) + above * Math.cos(angle)]);
    };
    for (let k = 0; k < side; k++) point(1 - (1 - Math.cos((Math.PI * k) / side)) / 2, 1);
    for (let k = 0; k < side; k++) point((1 - Math.cos((Math.PI * k) / side)) / 2, -1);
    rings.push(ring);
  }
  const heights = rings.flat().map((q) => q[2]);
  const blade = loft(rings).translate(0, 0, -(Math.max(...heights) + Math.min(...heights)) / 2);
  if (carbon) {
    // The cloth lies on the blade as it was laid: along its own x and y.
    const { position, uv } = blade.attributes;
    for (let i = 0; i < uv.count; i++) uv.setXY(i, position.getX(i) / CLOTH, position.getY(i) / CLOTH);
  }
  for (let k = 0; k < blades; k++) p.add(name, spun(blade, (k * TURN) / blades), 0.9);

  const o = detail ? 0.0004 : 0;
  const sides = [8, 20, 40][detail];
  p.add(name, turned([[0.001, -h], [hub - o, -h], [hub, -h + o], [hub, h - o], [hub - o, h], [0.001, h]], sides));
  const mark = spin > 0 ? "steel" : "screw";
  if (fix === "nut" && detail) {
    const flat = 0.004;
    const six = Array.from({ length: 6 }, (_, k) => [(flat / Math.cos(TURN / 12)) * Math.cos((k * TURN) / 6), (flat / Math.cos(TURN / 12)) * Math.sin((k * TURN) / 6)]);
    p.sheet(sheet(six, [circle(0, 0, 0.00251, 16)], 0.0042, 0.0003), h, [mark, mark]);
    p.add(mark, turned([[0.00251, h], [1.28 * flat, h], [1.28 * flat, h + 0.0008], [flat, h + 0.0014], [0.00251, h + 0.0014]], sides));
  } else if (fix === "self") {
    p.add(mark, turned([[0, h], [0.72 * hub, h], [0.68 * hub, h + 0.0014], [0.4 * hub, h + 0.0026], [0, h + 0.003]], sides));
  } else if (fix === "plate") {
    p.add(mark, turned([[0, h], [0.01, h], [0.01, h + 0.0009], [0.0096, h + 0.0012], [0, h + 0.0012]], sides));
    if (detail === 2) for (const y of [-0.006, 0.006]) p.screw(0, y, h + 0.0005, 0.003);
    // And the disc under it, on the bell.
    p.add(mark, turned([[0.001, -0.0039], [0.01, -0.0039], [0.01, -h], [0.001, -h]], sides));
  }
  return p.done();
}
