// A drone from its look (jineta/guarnes/look.py; phase 22b): its parts one by one for
// the hangar, or whole for the screens that fly it, with as much detail as there is
// room for. In the drone's axes: x forward, y right, z down.

import * as THREE from "three";

import { autopilot, battery, box, computer, controllers } from "./boards.js";
import { frame } from "./frame.js";
import { made, material, paint } from "./materials.js";
import { motor, propeller } from "./rotor.js";
import { joined } from "./shapes.js";

export const DETAIL = { many: 0, few: 1, close: 2 };

const FEW = 4; // drones at once: with more, all but the first are drawn lightly

/** How closely to draw drone `k` of `count` seen at once. The first is the one the
 * camera follows and the others are compared with: always close. The rule keeps 16
 * and 64 drones quicker to draw than as many of the X500's model (phase 18), which
 * is how smooth the viewer was. */
export function detailOf(k, count) {
  if (k === 0 || count <= 2) return DETAIL.close;
  return count <= FEW ? DETAIL.few : DETAIL.many;
}

// ---- what is kept ----------------------------------------------------------------------

/** What was made last, by name; the oldest goes when there are too many. */
class Shelf {
  constructor(most, free) {
    Object.assign(this, { most, free, kept: new Map() });
  }

  get(key, make) {
    let value = this.kept.get(key);
    if (value === undefined) value = make();
    else this.kept.delete(key); // back to the end: used last
    this.kept.set(key, value);
    if (this.kept.size > this.most) {
      const [oldest, gone] = this.kept.entries().next().value;
      this.kept.delete(oldest);
      this.free(gone); // three.js sends it again if something still draws it
    }
    return value;
  }
}

const meshes = new Shelf(120, (pieces) => Object.values(pieces).forEach((g) => g.dispose()));
const drones = new Shelf(24, () => {}); // their meshes may be on another screen

/** The meshes of a part, by material, made once for each size and detail. */
const piece = (make, detail, ...of) =>
  meshes.get(`${make.name}|${detail}|${JSON.stringify(of)}`, () => make(...of, detail));

// ---- the parts --------------------------------------------------------------------------

/** Where a propeller is drawn: on its motor, held by its nut, or where the physics has
 * it (see jineta/guarnes/look.py). */
export const hubOf = (look, rotor) =>
  look.propeller.fix === "nut" ? rotor.at[2] - look.motor.body - 0.0031 : rotor.hub;

/** The parts of a drone: { ref, at, make(detail), hit }. `ref` is what the hangar
 * selects; `turns`, the rotor it turns with; `hit`, a plain solid to point at. */
export function partsOf(look) {
  const { frame: f, motor: m, propeller: b } = look;
  const [length, width, thick] = f.plate;
  const parts = [
    {
      ref: "frame",
      at: [0, 0, 0],
      make: (d) => piece(frame, d, f, look.rotors.map(({ at }) => ({ at }))),
      hit: { box: [length, width, f.gap + thick] },
    },
    { ref: "frame", at: look.autopilot.at, make: (d) => piece(autopilot, d, look.autopilot) },
  ];
  if (look.esc) {
    // On the plate above the arms; the physics has it a little lower.
    const z = Math.min(look.esc.at[2], -f.arm_height - f.arm[1] / 2 - thick - look.esc.size[2] / 2);
    parts.push({ ref: "frame", at: [look.esc.at[0], look.esc.at[1], z], make: (d) => piece(controllers, d, look.esc) });
  }
  look.rotors.forEach((rotor, k) => {
    const hub = hubOf(look, rotor);
    parts.push(
      { ref: "pair", at: rotor.at, make: (d) => piece(motor, d, m).base, hit: { tube: [m.diameter / 2, m.body], at: [0, 0, -m.body / 2] } },
      { ref: "pair", at: rotor.at, turns: k, make: (d) => piece(motor, d, m).bell },
      {
        ref: "pair",
        at: [rotor.at[0], rotor.at[1], hub],
        turns: k,
        make: (d) => piece(propeller, d, b, rotor.spin),
        hit: { box: [b.diameter, 0.11 * b.diameter, 0.004] },
      },
    );
  });
  const { size, at, label } = look.battery;
  parts.push({ ref: "battery", at, make: (d) => piece(battery, d, { size, label }), hit: { box: size } });
  look.loads.forEach((load, i) => {
    const make = load.kind === "computer" ? computer : box;
    parts.push({ ref: `load${i}`, at: load.at, make: (d) => piece(make, d, { size: load.size }), hit: { box: load.size } });
  });
  return parts;
}

/** Meshes of some pieces, each of its material. */
export function drawn(pieces, look = "plain") {
  return Object.entries(pieces).map(([name, g]) => {
    const mesh = new THREE.Mesh(g, material(name, look));
    mesh.castShadow = mesh.receiveShadow = true;
    return mesh;
  });
}

// ---- whole ------------------------------------------------------------------------------

/** Several placed parts as one mesh a material; `many`, as one mesh with its colours
 * in its points, so that sixty-four drones are few orders to the graphics card. */
function together(parts, from, detail) {
  const of = {};
  for (const { at, make } of parts)
    for (const [name, g] of Object.entries(make(detail))) {
      const placed = g.clone().translate(at[0] - from[0], at[1] - from[1], at[2] - from[2]);
      if (detail === DETAIL.many) {
        // One material for all: what a metal reflects is darker than its colour.
        const [colour, metal] = made(name);
        const [r, gr, b] = new THREE.Color(colour).multiplyScalar(1 - 0.55 * metal).toArray();
        const n = placed.attributes.position.count;
        placed.deleteAttribute("uv");
        placed.setAttribute("color", new THREE.Float32BufferAttribute(Array.from({ length: n }, () => [r, gr, b]).flat(), 3));
        (of.paint ??= []).push(placed);
      } else (of[name] ??= []).push(placed);
    }
  return Object.entries(of).map(([name, list]) => {
    const mesh = new THREE.Mesh(joined(list), name === "paint" ? paint() : material(name));
    mesh.castShadow = true;
    // Its own shadow falls on it only when it is looked at closely.
    mesh.receiveShadow = detail === DETAIL.close;
    return mesh;
  });
}

/** A whole drone from its centre of mass, its rotors named "rotor_0"... to turn about
 * z. Each is a copy that shares its meshes with the others like it. */
export function assembled(look, detail) {
  const whole = drones.get(`${detail}|${JSON.stringify(look)}`, () => {
    const group = new THREE.Group();
    const parts = partsOf(look);
    group.add(...together(parts.filter((part) => part.turns === undefined), look.center, detail));
    look.rotors.forEach(({ at }, k) => {
      const rotor = new THREE.Group();
      rotor.name = `rotor_${k}`;
      rotor.position.set(...at.map((v, i) => v - look.center[i]));
      rotor.add(...together(parts.filter((part) => part.turns === k), at, detail));
      group.add(rotor);
    });
    return group;
  });
  return whole.clone(true);
}
