// Tests for the parts of a drone as they are drawn (phase 22b, tribuna/app/src/parts/),
// run with node by tests/test_look.py, which gives the looks of the hangar's five
// drones (DRONES): their sizes against the physics', the blades against the rotors'
// sense, their pitch and their weight, and how light a drone is when there are many.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import * as THREE from "../../tribuna/app/node_modules/three/build/three.module.js";
import { autopilot, battery, box, computer, controllers } from "../../tribuna/app/src/parts/boards.js";
import { DETAIL, assembled, detailOf, partsOf } from "../../tribuna/app/src/parts/drone.js";
import { frame, openings, truss } from "../../tribuna/app/src/parts/frame.js";
import { CLOTH, material, over, studio, twill } from "../../tribuna/app/src/parts/materials.js";
import { motor, propeller, twist } from "../../tribuna/app/src/parts/rotor.js";
import { bar, block, finished, rounded, sheet, turned, volume } from "../../tribuna/app/src/parts/shapes.js";

const { drones: DRONES, propellers: PROPELLERS } = JSON.parse(readFileSync(process.env.DRONES, "utf8"));
const LEVELS = [0, 1, 2];
const X500 = 20681; // triangles of the X500's model (tribuna/models/models.json)
const close = (a, b, by, what) => assert.ok(Math.abs(a - b) <= by, `${what}: ${a}, not ${b}`);

/** The points of some pieces, those whose material passes. */
function* points(pieces, which = () => true) {
  for (const [name, g] of Object.entries(pieces)) {
    if (!which(name)) continue;
    const p = g.attributes.position;
    for (let i = 0; i < p.count; i++) yield [p.getX(i), p.getY(i), p.getZ(i)];
  }
}
function extent(pieces, which) {
  const low = [Infinity, Infinity, Infinity];
  const high = [-Infinity, -Infinity, -Infinity];
  for (const p of points(pieces, which))
    p.forEach((v, i) => {
      low[i] = Math.min(low[i], v);
      high[i] = Math.max(high[i], v);
    });
  return { low, high };
}
const triangles = (g) => (g.index ? g.index.count : g.attributes.position.count) / 3;
function weigh(object) {
  let [count, meshes] = [0, 0];
  object.traverse((o) => {
    if (!o.isMesh) return;
    meshes++;
    count += triangles(o.geometry);
  });
  return { count, meshes };
}

/** How far a blade is turned from flat at its section nearest to a radius, and that
 * radius, going the way `spin` turns it: seen from above, +1 is counter-clockwise, so
 * the blade ahead (+x) goes towards -y (y is right). Positive: its front edge is the
 * high one, and it pushes air down. */
function slope(at, r, spin) {
  const ahead = at.filter(([x, y]) => x > 0 && Math.abs(y) < 0.5 * r).map(([x, y, z]) => ({ r: Math.hypot(x, y), y: -spin * y, up: -z }));
  const near = ahead.reduce((best, p) => (Math.abs(p.r - r) < Math.abs(best - r) ? p.r : best), Infinity);
  const section = ahead.filter((p) => Math.abs(p.r - near) < 1e-6).sort((p, q) => p.y - q.y);
  const [back, front] = [section[0], section.at(-1)];
  return [Math.atan2(front.up - back.up, front.y - back.y), near];
}

// ---- shapes ------------------------------------------------------------------------------

test("a solid has the volume of the textbook, and looks outwards", () => {
  const n = 400;
  close(volume(turned([[0, 0], [0.01, 0], [0.01, 0.02], [0, 0.02]], n)), Math.PI * 1e-4 * 0.02, 2e-9, "cylinder");
  // A ring, by Pappus: its section times the way of its centre.
  close(volume(turned([[0.02, 0], [0.03, 0], [0.03, 0.01], [0.02, 0.01]], n)), 1e-4 * 2 * Math.PI * 0.025, 1e-9, "ring");
  close(volume(bar([0, 0, 0], [0.03, 0.04, 0], 0.01, n)), Math.PI * 1e-4 * 0.05, 2e-9, "bar");
  close(volume(bar([0, 0, 0.05], [0, 0, 0], 0.01, n)), Math.PI * 1e-4 * 0.05, 2e-9, "a bar standing");
  close(volume(block([0, 0.1], [0, 0.05], [0, 0.02])), 1e-4, 2e-6, "block");
  // A part of a turn is closed too, and a fraction of a side leaves no gap.
  close(volume(turned([[0.02, 0], [0.03, 0], [0.03, 0.01], [0.02, 0.01]], n, { from: 0, to: Math.PI / 2 })), (1e-4 * 2 * Math.PI * 0.025) / 4, 1e-9, "a quarter");
  close(volume(turned([[0, 0], [0.01, 0], [0.01, 0.02], [0, 0.02]], 10.6)), volume(turned([[0, 0], [0.01, 0], [0.01, 0.02], [0, 0.02]], 11)), 1e-15, "10.6 sides");
});

test("a sheet is cut through, whichever way round its corners are given", () => {
  const square = (r) => [[-r, -r], [r, -r], [r, r], [-r, r]];
  const area = 0.1 ** 2 - 0.04 ** 2;
  for (const outer of [square(0.05), square(0.05).reverse()])
    for (const inner of [square(0.02), square(0.02).reverse()]) {
      const { faces, edge } = sheet(outer, [inner], 0.002);
      const whole = finished(faces);
      const p = whole.attributes.position;
      let up = 0;
      const [a, b, c] = [0, 0, 0].map(() => new THREE.Vector3());
      for (let i = 0; i < whole.index.count; i += 3) {
        [a, b, c].forEach((v, k) => v.fromBufferAttribute(p, whole.index.getX(i + k)));
        const cross = b.clone().sub(a).cross(c.clone().sub(a));
        if (cross.z > 0) up += cross.z / 2;
      }
      close(up, area, 1e-9, "the face's area");
      assert.ok(triangles(edge) >= 16, "an edge outside and one inside");
    }
});

test("a corner is rounded by the radius asked, inside and out", () => {
  const at = rounded([[0, 0, 0.01], [0.1, 0, 0], [0.1, 0.1, 0], [0, 0.1, 0]], 8);
  for (const [x, y] of at.slice(0, 9)) close(Math.hypot(x - 0.01, y - 0.01), 0.01, 1e-12, "the arc");
  assert.equal(at.length, 9 + 3);
});

test("a curve is smooth and an edge is not, in a part of millimetres", () => {
  // three.js takes points nearer than 1 cm for one: a motor's normals would all mix.
  const g = finished(turned([[0, 0], [0.004, 0], [0.004, 0.006], [0, 0.006]], 48));
  const { position: p, normal: n } = g.attributes;
  let [side, flat] = [0, 0];
  for (let i = 0; i < p.count; i++) {
    const r = Math.hypot(p.getX(i), p.getY(i));
    if (Math.abs(n.getZ(i)) > 0.5) {
      flat++;
      close(Math.abs(n.getZ(i)), 1, 1e-4, "a lid looks straight up");
    } else {
      side++;
      close((n.getX(i) * p.getX(i) + n.getY(i) * p.getY(i)) / r, 1, 1e-3, "the side looks out from its axis");
    }
  }
  assert.ok(side >= 96 && flat >= 96);
});

// ---- motor and propeller --------------------------------------------------------------------

for (const [name, { look }] of Object.entries(DRONES)) {
  test(`${name}: the motor has the size its maker gives`, () => {
    for (const detail of LEVELS) {
      const { base, bell } = motor(look.motor, detail);
      const R = look.motor.diameter / 2;
      const { low, high } = extent(bell);
      const r = Math.max(...[...points(bell)].map(([x, y]) => Math.hypot(x, y)));
      close(r, R, 1e-6, "its radius");
      assert.ok([...points(base)].every(([x, y]) => Math.hypot(x, y) < R), "the mount is under the bell");
      close(extent(base).high[2], 0, 1e-6, "it stands on the arm (z down)");
      assert.ok(high[2] < -0.0005, "the bell does not touch the arm");
      // Its shaft ends where the height says; a stub on those without it.
      const top = detail === 0 ? look.motor.body : Math.max(look.motor.height, look.motor.body + 0.004);
      close(-low[2], top, 1e-6, "its height");
    }
    // Coils and magnets, as many as it has, and they do not meet.
    const { base, bell } = motor(look.motor, 2);
    const about = (g, n) => new Set([...points({ g })].map(([x, y]) => (Math.round((Math.atan2(y, x) / (2 * Math.PI)) * n) + n) % n)).size;
    assert.equal(about(base.copper, look.motor.poles[0]), look.motor.poles[0]);
    assert.equal(triangles(bell.magnet) % look.motor.poles[1], 0);
    const inside = Math.min(...[...points({ m: bell.magnet })].map(([x, y]) => Math.hypot(x, y)));
    const outside = Math.max(...[...points(base, (m) => m === "copper" || m === "stator")].map(([x, y]) => Math.hypot(x, y)));
    assert.ok(outside < inside, "the bell turns round the stator without touching it");
  });

  test(`${name}: the propeller has its radius, its pitch and its sense`, () => {
    const b = look.propeller;
    const R = b.diameter / 2;
    const cloth = b.made === "carbon" ? "carbon" : `blade:${b.colour}`;
    for (const spin of [1, -1])
      for (const detail of LEVELS) {
        const pieces = propeller(b, spin, detail);
        const blade = [...points(pieces, (m) => m === cloth)];
        const far = Math.max(...blade.map(([x, y]) => Math.hypot(x, y)));
        close(far, R, 1e-6, "its radius");
        const { low, high } = extent(pieces, (m) => m === cloth);
        assert.ok(low[2] >= -0.004 && high[2] <= 0.004, "in the disc the physics has, 8 mm");
      }
    for (const spin of [1, -1]) {
      const at = [...points(propeller(b, spin, 2), (m) => m === cloth)];
      for (const share of [0.3, 0.45, 0.6, 0.75, 0.9]) {
        const [angle, r] = slope(at, share * R, spin);
        close(angle, twist(b.pitch, r), 0.03, `its angle at ${share} of the radius`);
      }
    }
    // The other one is its mirror image.
    const [one, two] = [1, -1].map((spin) => volume(propeller(b, spin, 2)[cloth]));
    assert.ok(one > 0 && Math.abs(one / two - 1) < 1e-6);
  });
}

test("a propeller of that shape weighs about what its maker says", () => {
  // Densities [kg/m^3]: polycarbonate, nylon with glass fibre, carbon in epoxy.
  const density = { nut: 1200, self: 1300, plate: 1600 };
  for (const { name, look, mass } of PROPELLERS) {
    const cloth = look.made === "carbon" ? "carbon" : `blade:${look.colour}`;
    const kilos = density[look.fix] * volume(propeller(look, 1, 2)[cloth]);
    assert.ok(kilos > 0.75 * mass && kilos < 1.1 * mass, `${name}: ${1000 * kilos} g, not ${1000 * mass}`);
  }
});

test("a blade is a screw: it advances its pitch in a turn", () => {
  close(twist(0.12, 0.12 / (2 * Math.PI)), Math.PI / 4, 1e-12, "45 degrees where the way round is the pitch");
  assert.ok(twist(0.12, 0.02) > twist(0.12, 0.06));
});

// ---- the frame --------------------------------------------------------------------------------

for (const [name, { look }] of Object.entries(DRONES)) {
  test(`${name}: the frame fits the physics'`, () => {
    const f = look.frame;
    const [length, width, thick] = f.plate;
    for (const detail of LEVELS) {
      const pieces = frame(f, look.rotors, detail);
      const { low, high } = extent(pieces);
      // It stands on the floor, and not in it (a light one's round skids have sides).
      close(high[2], look.ground, detail ? 0.0006 : 0.004, `the floor, detail ${detail}`);
      assert.ok(high[2] <= look.ground + 0.0004);
      // Its arms reach their motors, and no more than what holds them.
      const reach = Math.max(...[...points(pieces)].map(([x, y]) => Math.hypot(x, y)));
      const motor = Math.max(...look.rotors.map(({ at: [x, y] }) => Math.hypot(x, y)));
      assert.ok(reach > motor && reach < motor + 0.03, `${reach}`);
      assert.ok(low[2] >= -(f.gap / 2 + thick / 2) - 0.0025, "nothing over the top plate but screws' heads");
    }
    // The top plate, by itself: as large as the physics', or a hair smaller.
    const top = [...points(frame(f, look.rotors, 2), (m) => m === "carbon" || m.startsWith("board"))].filter(([, , z]) => Math.abs(z + f.gap / 2 + thick / 2) < 1e-5);
    const [x, y] = [0, 1].map((axis) => Math.max(...top.map((p) => p[axis])) - Math.min(...top.map((p) => p[axis])));
    assert.ok(x <= length + 1e-6 && x > 0.99 * length, `long ${x}`);
    assert.ok(y <= width + 1e-6 && y > 0.7 * width, `wide ${y}`);
  });

  test(`${name}: its plates' openings are inside them and apart`, () => {
    for (const plate of Object.values(look.frame.plates)) {
      const corners = plate.outline;
      const [x0, x1] = [Math.min(...corners.map((c) => c[0])), Math.max(...corners.map((c) => c[0]))];
      const y1 = Math.max(...corners.map((c) => c[1]));
      const boxes = openings(plate, 2).map((points) => [0, 1].map((axis) => points.map((p) => p[axis])).map((v) => [Math.min(...v), Math.max(...v)]));
      assert.ok(boxes.length >= 8);
      for (const [[a, b], [c, d]] of boxes) assert.ok(a > x0 && b < x1 && c > -y1 && d < y1);
      // Never one on another: their middles are apart by more than a millimetre.
      const middles = boxes.map(([[a, b], [c, d]]) => [(a + b) / 2, (c + d) / 2]);
      middles.forEach(([x, y], i) => middles.slice(i + 1).forEach(([u, v]) => assert.ok(Math.hypot(x - u, y - v) > 0.001, `${x} ${y}`)));
    }
  });
}

test("a cross in a rectangle leaves its bars as wide as asked", () => {
  const [length, width, web] = [0.03, 0.02, 0.002];
  const four = truss([0.1, length, width, web]);
  const area = (p) => Math.abs(p.reduce((s, [x, y], i) => s + x * p[(i + 1) % 3][1] - p[(i + 1) % 3][0] * y, 0)) / 2;
  for (const triangle of four)
    for (const [x, y] of triangle) assert.ok(Math.abs(x - 0.1) <= length / 2 + 1e-12 && Math.abs(y) <= width / 2 + 1e-12);
  // Every corner is half a bar from both diagonals, or more.
  const long = Math.hypot(length, width);
  for (const [x, y] of four.flat())
    for (const s of [1, -1]) assert.ok(Math.abs((x - 0.1) * width - s * y * length) / long >= web / 2 - 1e-12);
  // What is left is the rectangle less two bars, their crossing counted once.
  const bars = 2 * web * long;
  assert.ok(four.reduce((s, t) => s + area(t), 0) > length * width - bars);
});

// ---- what it carries ------------------------------------------------------------------------------

test("what a drone carries is inside its size", () => {
  const cases = [
    [autopilot, { size: [0.0533, 0.039, 0.0162] }],
    [controllers, { size: [0.045, 0.037, 0.006] }],
    [computer, { size: [0.1, 0.079, 0.021] }],
    [box, { size: [0.06, 0.04, 0.03] }],
    [box, { size: [0.01, 0.2, 0.004] }],
    [battery, { size: [0.078, 0.0395, 0.033], label: "6S 1300 mAh" }],
    [battery, { size: [0.175, 0.065, 0.058], label: "6S 10000 mAh" }],
  ];
  for (const [make, spec] of cases)
    for (const detail of LEVELS) {
      // A battery's wires and plugs come out behind it.
      const own = make === battery ? (m) => m === "wrap" || m.startsWith("label") : () => true;
      const { low, high } = extent(make(spec, detail), own);
      spec.size.forEach((side, i) => {
        assert.ok(high[i] <= side / 2 + 2e-4 && low[i] >= -side / 2 - 2e-4, `${make.name} ${detail} axis ${i}`);
        assert.ok(high[i] - low[i] > 0.9 * side, `${make.name} ${detail} fills axis ${i}: ${high[i] - low[i]}`);
      });
    }
  const wires = extent(battery(cases[5][1], 2), (m) => m.startsWith("wire"));
  assert.ok(wires.low[0] < -0.05 && wires.high[0] < 0, "the leads come out behind");
});

// ---- materials ----------------------------------------------------------------------------------------

test("the cloth is a 2x2 twill, and its picture repeats without a seam", () => {
  for (let i = 0; i < 4; i++) {
    const row = [0, 1, 2, 3].map((j) => over(i, j));
    assert.equal(row.filter(Boolean).length, 2, "over two, under two");
    assert.deepEqual([0, 1, 2, 3].map((j) => over(i + 1, j + 1)), row, "a step aside each row");
    assert.equal(over(i + 4, 0), over(i, 0));
    assert.equal(over(i - 4, 0), over(i, 0));
  }
  const side = 64;
  const { fibres, relief } = twill(side);
  for (let y = 0; y < side; y += 5)
    for (let x = 0; x < side; x += 5) {
      const along = over(Math.floor((4 * x) / side), Math.floor((4 * y) / side));
      const at = 4 * (y * side + x);
      assert.equal(fibres.image.data[at], along ? 255 : 128);
      const n = [0, 1, 2].map((k) => (2 * relief.image.data[at + k]) / 255 - 1);
      close(Math.hypot(...n), 1, 0.02, "a normal");
      assert.ok(n[2] > 0.8);
    }
  assert.equal(CLOTH, 0.008);
});

test("the lamps are above (up is -z)", () => {
  const { image } = studio(64);
  let [up, down] = [0, 0];
  for (let j = 0; j < image.height; j++)
    for (let i = 0; i < image.width; i++) {
      const a = ((i + 0.5) / image.width - 0.5) * 2 * Math.PI;
      const b = ((j + 0.5) / image.height - 0.5) * Math.PI;
      const z = Math.cos(b) * Math.sin(a); // three.js's direction of this point
      const light = THREE.DataUtils.fromHalfFloat(image.data[4 * (j * image.width + i)]) * Math.cos(b);
      if (z < 0) up += light;
      else down += light;
    }
  assert.ok(up > 3 * down, `${up} ${down}`);
});

test("a part that is chosen or wrong is marked, and keeps what it is made of", () => {
  for (const name of ["carbon", "shell:12694f", "wrap"]) {
    const [plain, chosen, wrong] = ["plain", "chosen", "wrong"].map((look) => material(name, look));
    assert.equal(material(name), plain, "the same one each time");
    assert.ok(chosen.color.b > chosen.color.r && wrong.color.r > wrong.color.b, name);
    assert.equal(plain.emissive.getHex(), 0);
    assert.equal(chosen.normalMap, plain.normalMap);
  }
});

// ---- a whole drone ------------------------------------------------------------------------------------

for (const [name, { look, rotors }] of Object.entries(DRONES))
  test(`${name}: whole, its rotors turn where the physics has them`, () => {
    for (const detail of LEVELS) {
      const drone = assembled(look, detail);
      drone.updateMatrixWorld(true);
      rotors.forEach(([x, y, z], k) => {
        const rotor = drone.getObjectByName(`rotor_${k}`);
        close(rotor.position.x, x, 2e-6, "forward");
        close(rotor.position.y, y, 2e-6, "right");
        close(rotor.position.z, look.rotors[k].at[2] - look.center[2], 2e-6, "on its arm");
        const hub = look.rotors[k].hub - look.center[2];
        close(hub, z, 2e-6, "its height");
        // On the bell, not up its thread.
        close(look.rotors[k].at[2] - look.rotors[k].hub, look.motor.body + 0.004, 2e-6, "on its motor");
        // The blades turn about their own axis: the farthest is as far on each side.
        const box = new THREE.Box3().setFromObject(rotor);
        const at = [];
        rotor.traverse((o) => o.isMesh && at.push(...points({ g: o.geometry })));
        const blades = at.filter(([, , h]) => Math.abs(h - (hub + look.center[2] - look.rotors[k].at[2])) < 0.0041);
        const [angle, r] = slope(blades, 0.3 * look.propeller.diameter, look.rotors[k].spin);
        close(angle, twist(look.propeller.pitch, r), 0.05, `rotor ${k} pushes air down`);
        for (const v of [box.max.x - x, x - box.min.x]) assert.ok(v < look.propeller.diameter / 2 + 1e-6);
      });
      assert.equal(drone.getObjectByName("rotor_4"), undefined);
      const { low, high } = (() => {
        const b = new THREE.Box3().setFromObject(drone);
        return { low: b.min, high: b.max };
      })();
      close(high.z + look.center[2], look.ground, 0.0045, "its feet");
      assert.ok(low.z < 0);
      // Its feet are as far on one side of the frame as on the other.
      if (look.frame.legs) {
        const feet = [];
        drone.children.filter((o) => o.isMesh).forEach((o) => feet.push(...points({ g: o.geometry })));
        const y = feet.filter(([, , h]) => h + look.center[2] > look.ground - 0.02).map((p) => p[1] + look.center[1]);
        close(Math.max(...y), -Math.min(...y), 1e-4, "right and left");
      }
    }
    assert.notEqual(assembled(look, 2), assembled(look, 2), "a copy each");
  });

test("with many drones, all but the first are light", () => {
  assert.deepEqual([0, 1].map((k) => detailOf(k, 2)), [DETAIL.close, DETAIL.close]);
  assert.deepEqual([0, 1, 3].map((k) => detailOf(k, 4)), [DETAIL.close, DETAIL.few, DETAIL.few]);
  assert.deepEqual([0, 1, 15].map((k) => detailOf(k, 16)), [DETAIL.close, DETAIL.many, DETAIL.many]);
  for (const [name, { look }] of Object.entries(DRONES)) {
    const [many, few, near] = LEVELS.map((detail) => weigh(assembled(look, detail)));
    assert.ok(many.count < few.count / 3 && few.count < near.count / 3, name);
    assert.ok(many.count < 8000 && many.meshes <= 5, `${name}: ${many.count} in ${many.meshes}`);
    // Lighter than as many of the X500's model, which is how smooth the viewer was.
    for (const count of [16, 64]) {
      let total = 0;
      for (let k = 0; k < count; k++) total += [many, few, near][detailOf(k, count)].count;
      assert.ok(total < 0.65 * count * X500, `${count} of the ${name}: ${total}`);
    }
  }
});

test("the drones alike share their meshes", () => {
  const { look } = DRONES["10 inch"];
  const of = (drone) => {
    const all = [];
    drone.traverse((o) => o.isMesh && all.push(o.geometry));
    return all;
  };
  const [a, b] = [assembled(look, 0), assembled(look, 0)].map(of);
  assert.ok(a.length > 0 && a.every((g, i) => g === b[i]));
});

test("the hangar can point at every part", () => {
  for (const { look } of Object.values(DRONES)) {
    const parts = partsOf(look);
    const refs = new Set(parts.map((part) => part.ref));
    assert.deepEqual([...refs].sort(), ["battery", "frame", ...look.loads.map((_, i) => `load${i}`), "pair"].sort());
    for (const ref of refs) assert.ok(parts.some((part) => part.ref === ref && part.hit), ref);
    assert.equal(parts.filter((part) => part.turns !== undefined).length, 8);
    // The same size again is the same mesh: nothing is made while a part is dragged.
    const at = parts.findIndex((part) => part.ref === "battery");
    assert.equal(partsOf(look)[at].make(2), parts[at].make(2));
  }
});
