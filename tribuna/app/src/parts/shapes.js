// The shapes the parts of a drone are made of (phase 22b): meshes worked out from
// sizes, with nothing loaded. Metres; z is up here, and each part is turned to the
// drone's axes (z down) once it is whole (`Pieces.done`).
//
// A mesh is points joined by triangles. Each point also has a normal, the direction
// its surface faces, which is what the light falls on: shared by the triangles round
// it, a cylinder of flat sides looks round; kept apart, an edge looks sharp.

import * as THREE from "three";
import {
  mergeGeometries,
  mergeVertices,
  toCreasedNormals,
} from "three/addons/utils/BufferGeometryUtils.js";

export const TURN = 2 * Math.PI;
const UNIT = 1e5; // units in a metre while points are compared: 10 micrometres

const three = () => new THREE.Vector3();

/** The volume a closed mesh holds [m^3], by the divergence theorem: negative when its
 * triangles look inwards. */
export function volume(g) {
  const p = g.attributes.position;
  const [a, b, c] = [three(), three(), three()];
  const count = g.index ? g.index.count : p.count;
  const at = (i) => (g.index ? g.index.getX(i) : i);
  let six = 0;
  for (let i = 0; i < count; i += 3) {
    a.fromBufferAttribute(p, at(i));
    b.fromBufferAttribute(p, at(i + 1));
    c.fromBufferAttribute(p, at(i + 2));
    six += a.dot(b.cross(c));
  }
  return six / 6;
}

/** The mesh with its triangles looking out. */
function outward(g) {
  if (volume(g) < 0) {
    const id = g.index.array;
    for (let i = 0; i < id.length; i += 3) [id[i], id[i + 1]] = [id[i + 1], id[i]];
  }
  return g;
}

/** Triangles over rings of the same number of points, one after the other; `caps`
 * closes the first and the last. uv: along the rings and round them, 0 to `repeat`. */
export function loft(rings, { caps = true, repeat = [1, 1] } = {}) {
  const n = rings[0].length;
  const [position, uv, index] = [[], [], []];
  rings.forEach((ring, i) => {
    for (let k = 0; k <= n; k++) {
      position.push(...ring[k % n]);
      uv.push((repeat[0] * i) / (rings.length - 1), (repeat[1] * k) / n);
    }
  });
  const at = (i, k) => i * (n + 1) + k;
  const same = (a, b) => [0, 1, 2].every((axis) => Math.abs(position[3 * a + axis] - position[3 * b + axis]) < 1e-9);
  // Where rings meet (on the axis of a turned profile) a triangle has no area.
  const add = (a, b, c) => same(a, b) || same(b, c) || same(c, a) || index.push(a, b, c);
  for (let i = 0; i + 1 < rings.length; i++)
    for (let k = 0; k < n; k++) {
      add(at(i, k), at(i + 1, k), at(i + 1, k + 1));
      add(at(i, k), at(i + 1, k + 1), at(i, k + 1));
    }
  for (const [i, first] of caps ? [[0, true], [rings.length - 1, false]] : []) {
    const middle = position.length / 3;
    const sum = [0, 1, 2].map((axis) => rings[i].reduce((s, p) => s + p[axis] / n, 0));
    position.push(...sum);
    uv.push(0, 0);
    for (let k = 0; k < n; k++)
      index.push(middle, ...(first ? [at(i, k), at(i, k + 1)] : [at(i, k + 1), at(i, k)]));
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
  g.setIndex(index);
  return outward(g);
}

/** A closed profile [[r, z], ...] turned about z; `from` and `to`, a part of a turn. */
export function turned(profile, about, { from = 0, to = TURN } = {}) {
  const segments = Math.max(Math.round(about), 3); // a fraction would leave a gap
  const whole = to - from > TURN - 1e-6;
  const rings = Array.from({ length: segments + 1 }, (_, i) => {
    const a = from + ((to - from) * i) / segments;
    return profile.map(([r, z]) => [r * Math.cos(a), r * Math.sin(a), z]);
  });
  return loft(rings, { caps: !whole });
}

/** A round bar between two points; `repeat` as in `loft`, uv in turns and metres. */
export function bar(from, to, radius, sides, { cloth = null, caps = true } = {}) {
  const [a, b] = [new THREE.Vector3(...from), new THREE.Vector3(...to)];
  const along = b.clone().sub(a);
  const u = three().crossVectors(along, Math.abs(along.z) > 0.9 * along.length() ? new THREE.Vector3(1, 0, 0) : new THREE.Vector3(0, 0, 1)).normalize();
  const v = three().crossVectors(along, u).normalize();
  const ring = (p) =>
    Array.from({ length: sides }, (_, k) => {
      const t = (TURN * k) / sides;
      return p.clone().addScaledVector(u, radius * Math.cos(t)).addScaledVector(v, radius * Math.sin(t)).toArray();
    });
  // A cloth closes round the bar: a whole number of its repeats.
  const repeat = cloth ? [along.length() / cloth, Math.max(Math.round((TURN * radius) / cloth), 1)] : [1, 1];
  return loft([ring(a), ring(b)], { caps, repeat });
}

/** A polygon [[x, y, radius], ...] with its corners rounded, as points. */
export function rounded(corners, steps = 6) {
  const out = [];
  corners.forEach(([x, y, radius = 0], i) => {
    const [px, py] = corners.at(i - 1);
    const [qx, qy] = corners[(i + 1) % corners.length];
    const a = new THREE.Vector2(px - x, py - y);
    const b = new THREE.Vector2(qx - x, qy - y);
    const [la, lb] = [a.length(), b.length()];
    a.divideScalar(la);
    b.divideScalar(lb);
    const half = Math.acos(THREE.MathUtils.clamp(a.dot(b), -1, 1)) / 2;
    const cut = Math.min(radius / Math.tan(half), 0.49 * la, 0.49 * lb);
    if (!(cut > 1e-9) || half > 1.56) return void out.push([x, y]);
    const r = cut * Math.tan(half);
    const mid = a.clone().add(b).normalize().multiplyScalar(r / Math.sin(half));
    const [cx, cy] = [x + mid.x, y + mid.y];
    const start = Math.atan2(y + a.y * cut - cy, x + a.x * cut - cx);
    const turn = Math.atan2(y + b.y * cut - cy, x + b.x * cut - cx) - start;
    const short = Math.atan2(Math.sin(turn), Math.cos(turn));
    for (let k = 0; k <= steps; k++) {
      const t = start + (short * k) / steps;
      out.push([cx + r * Math.cos(t), cy + r * Math.sin(t)]);
    }
  });
  return out;
}

export const circle = (x, y, r, n = 24) =>
  Array.from({ length: n }, (_, k) => [x + r * Math.cos((TURN * k) / n), y + r * Math.sin((TURN * k) / n)]);

/** A slot `width` wide whose ends are round, between two points. */
export function slot([ax, ay], [bx, by], width, n = 6) {
  const t = Math.atan2(by - ay, bx - ax);
  const end = (x, y, from) =>
    Array.from({ length: n + 1 }, (_, k) => {
      const a = from + (Math.PI * k) / n;
      return [x + (width / 2) * Math.cos(a), y + (width / 2) * Math.sin(a)];
    });
  return [...end(bx, by, t - Math.PI / 2), ...end(ax, ay, t + Math.PI / 2)];
}

/** A sheet cut to an outline, from z = 0 up, with openings through it: its faces, and
 * the edge the cut leaves. The faces' uv are their own x and y [m]; the edge's v is
 * the height, for the layers it shows. */
export function sheet(outline, openings, thickness, bevel = 0) {
  const path = (points) => points.map(([x, y]) => new THREE.Vector2(x, y));
  const shape = new THREE.Shape(path(outline));
  shape.holes = openings.map((points) => new THREE.Path(path(points)));
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: thickness - 2 * bevel,
    bevelEnabled: bevel > 0,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelOffset: -bevel,
    bevelSegments: 1,
    steps: 1,
    curveSegments: 1,
  }).translate(0, 0, bevel);
  const [faces, edge] = [0, 1].map((m) => {
    const part = new THREE.BufferGeometry();
    for (const name of ["position", "uv"]) {
      const { array, itemSize } = g.attributes[name];
      const own = g.groups
        .filter((group) => group.materialIndex === m)
        .flatMap(({ start, count }) => Array.from(array.subarray(start * itemSize, (start + count) * itemSize)));
      part.setAttribute(name, new THREE.Float32BufferAttribute(own, itemSize));
    }
    return part;
  });
  const p = edge.attributes.position;
  for (let i = 0; i < p.count; i++) edge.attributes.uv.setXY(i, p.getX(i) + p.getY(i), p.getZ(i));
  return { faces, edge };
}

/** A block with round corners seen from above (`round` [m]) and a thin bevel. */
export function block([x0, x1], [y0, y1], [z0, z1], round = 0, steps = 3) {
  const corners = [[x0, y0, round], [x1, y0, round], [x1, y1, round], [x0, y1, round]];
  const at = round > 0 ? rounded(corners, steps) : corners.map(([x, y]) => [x, y]);
  const b = Math.min(0.0004, (z1 - z0) / 4);
  const [cx, cy] = [(x0 + x1) / 2, (y0 + y1) / 2];
  const [kx, ky] = [1 - (2 * b) / (x1 - x0), 1 - (2 * b) / (y1 - y0)];
  const ring = (z, small) => at.map(([x, y]) => (small ? [cx + kx * (x - cx), cy + ky * (y - cy), z] : [x, y, z]));
  return loft([ring(z0, true), ring(z0 + b, false), ring(z1 - b, false), ring(z1, true)]);
}

/** A wire along points. */
export const cable = (points, radius, detail) =>
  new THREE.TubeGeometry(
    new THREE.CatmullRomCurve3(points.map((p) => new THREE.Vector3(...p))),
    detail === 2 ? 30 : 10,
    radius,
    detail === 2 ? 9 : 5,
  );

/** The normals: shared by the triangles that meet at less than `crease` [rad]. */
export function finished(g, crease = 0.6) {
  // three.js takes points nearer than 0.01 for one: right for a room in metres, not
  // for a motor. They are compared in units of 10 micrometres.
  const plain = g.clone().scale(UNIT, UNIT, UNIT);
  for (const name of Object.keys(plain.attributes))
    if (!["position", "uv"].includes(name)) plain.deleteAttribute(name);
  return mergeVertices(toCreasedNormals(plain, crease)).scale(1 / UNIT, 1 / UNIT, 1 / UNIT);
}

export const joined = (list) => (list.length === 1 ? list[0] : mergeGeometries(list));

/** A part while it is made: its meshes by what they are made of (materials.js). */
export class Pieces {
  constructor() {
    this.of = {};
    this.place = null;
  }

  add(material, g, crease) {
    const whole = finished(g, crease);
    if (this.place) whole.applyMatrix4(this.place);
    (this.of[material] ??= []).push(whole);
    return this;
  }

  /** What `make` adds, turned about z and moved. */
  at([x, y, z], turn, make) {
    const before = this.place;
    this.place = new THREE.Matrix4().makeRotationZ(turn).setPosition(x, y, z);
    if (before) this.place.premultiply(before);
    make(this);
    this.place = before;
    return this;
  }

  /** A sheet: carbon and its cut edge unless said. */
  sheet({ faces, edge }, z = 0, [face, side] = ["carbon", "edge"]) {
    return this.add(face, faces.translate(0, 0, z)).add(side, edge.translate(0, 0, z));
  }

  /** The socket head of a screw of a diameter, on (x, y, z), looking up or down. */
  screw(x, y, z, d = 0.003, down = false) {
    const six = (r) => circle(0, 0, r, 6);
    const head = sheet(circle(0, 0, 0.9 * d, 18), [six(0.46 * d)], 0.6 * d, 0.0002);
    const floor = turned([[0, 0], [0.55 * d, 0], [0.55 * d, 0.2 * d], [0, 0.2 * d]], 8);
    for (const g of [head.faces, head.edge, floor])
      this.add("screw", (down ? g.rotateX(Math.PI) : g).translate(x, y, z));
    return this;
  }

  /** One mesh a material, in the drone's axes: x forward, y right, z down. */
  done() {
    return Object.fromEntries(
      Object.entries(this.of).map(([name, list]) => [name, joined(list).rotateX(Math.PI)]),
    );
  }
}
