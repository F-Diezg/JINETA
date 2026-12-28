// Tests for the drone being built as data (phase 22, tribuna/app/src/hangar/recipe.js),
// run with node (tests/test_hangar.py runs them inside pytest when node is installed).

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  carried,
  changed,
  chosen,
  copied,
  found,
  has,
  loaded,
  moved,
  snap,
  unloaded,
} from "../../tribuna/app/src/hangar/recipe.js";

const recipe = {
  frame: "f",
  pair: "p",
  battery: { part: "b", shelf: "bottom", forward: 0, right: 0 },
  loads: [
    { part: "camera", shelf: "top", forward: 0.01, right: 0 },
    { part: "own", name: "Load", mass: 0.1, size: [0.06, 0.04, 0.03], shelf: "top", forward: 0, right: 0 },
  ],
};
const before = JSON.stringify(recipe);
const plate = [0.144, 0.1];

test("a carried part is found by its ref", () => {
  assert.equal(carried(recipe, "battery").part, "b");
  assert.equal(carried(recipe, "load1").name, "Load");
  for (const ref of ["load2", "frame", "pair", null, undefined, "loads"])
    assert.equal(carried(recipe, ref), null);
});

test("a part moves over its shelf, on the grid, its middle on the plate", () => {
  const at = (r, ref) => [carried(r, ref).forward, carried(r, ref).right];
  assert.deepEqual(at(moved(recipe, "battery", [0.0123, -0.0071], plate, 0.005), "battery"), [0.01, -0.005]);
  assert.deepEqual(at(moved(recipe, "load0", [0.0123, -0.0071], plate), "load0"), [0.0123, -0.0071]);
  assert.deepEqual(at(moved(recipe, "load1", [1, -1], plate, 0.005), "load1"), [0.072, -0.05]);
  assert.equal(moved(recipe, "load1", [1, 1], plate).loads[0], recipe.loads[0]);
  assert.ok(Object.is(snap(-0.0001, 0.005), 0)); // no "-0" in a file
});

test("another frame, motor or battery takes the old one's place", () => {
  assert.equal(chosen(recipe, "frames", "x").frame, "x");
  assert.equal(chosen(recipe, "pairs", "x").pair, "x");
  assert.deepEqual(chosen(recipe, "batteries", "x").battery, { ...recipe.battery, part: "x" });
  assert.ok(has(recipe, "frames", "f") && has(recipe, "pairs", "p"));
  assert.ok(has(recipe, "batteries", "b") && has(recipe, "loads", "own"));
  assert.ok(!has(recipe, "pairs", "f") && !has(recipe, "loads", "b"));
});

test("loads are added, copied and taken away", () => {
  const own = { key: "own", name: "Load", facts: "x", source: "x", mass: 0.1, size: [1, 2, 3] };
  let [next, ref] = loaded(recipe, own);
  assert.equal(ref, "load2");
  assert.deepEqual(next.loads[2], {
    part: "own", name: "Load", mass: 0.1, size: [1, 2, 3], shelf: "top", forward: 0, right: 0,
  });
  // The catalogue's own numbers are not copied: they are read there.
  [next] = loaded(recipe, { ...own, key: "camera" });
  assert.deepEqual(next.loads[2], { part: "camera", shelf: "top", forward: 0, right: 0 });
  [next, ref] = copied(recipe, "load0");
  assert.equal(ref, "load2");
  assert.deepEqual(next.loads[2], { ...recipe.loads[0], forward: 0.03 });
  assert.deepEqual(copied(recipe, "battery"), [recipe, "battery"]);
  assert.deepEqual(unloaded(recipe, "load0").loads, [recipe.loads[1]]);
  assert.deepEqual(changed(recipe, "load1", { mass: 1 }).loads[1].mass, 1);
  assert.equal(JSON.stringify(recipe), before); // and nothing changed in place
});

test("the filter wants every word", () => {
  const parts = [
    { name: "Tattu 6S 6000 mAh", facts: "6S 6 Ah, 885 g" },
    { name: "Tattu 4S 5200 mAh", facts: "4S 5.2 Ah, 436 g" },
  ];
  assert.equal(found(parts, " ").length, 2);
  assert.deepEqual(found(parts, "tattu 4s"), [parts[1]]);
  assert.deepEqual(found(parts, "885"), [parts[0]]);
  assert.equal(found(parts, "4s 885").length, 0);
});
