// Tests for the course editor's course (phase 21, tribuna/app/src/editor/course.js),
// run with node (tests/test_editor.py runs them inside pytest when node is
// installed). A last line prints solids for Python to hold against the
// simulator's own geometry.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  EMPTY,
  KEPT,
  PARTS,
  added,
  duplicated,
  heading,
  headingTo,
  heightOf,
  heights,
  history,
  margin,
  movedPart,
  nameOf,
  newPart,
  partOf,
  placeOf,
  problem,
  raisedPart,
  redone,
  removed,
  reordered,
  snap,
  step,
  turnedPart,
  undone,
  withPart,
} from "../../tribuna/app/src/editor/course.js";

const ROOM = EMPTY.room.size; // 14 x 9 x 4
const with_ = (...ids) =>
  ids.reduce((course, [id, x, y]) => {
    const part = newPart(course, id, [x, y]);
    return added(course, part.thickness ? "gate" : "obstacle", part)[0];
  }, EMPTY);

test("numbers go to the grid without binary dust", () => {
  assert.equal(snap(0.3000001, 0.1), 0.3);
  assert.equal(snap(1.13, 0.25), 1.25);
  assert.equal(snap(1.23456, 0), 1.2346);
  assert.ok(Object.is(snap(-0.01, 0.25), 0)); // not -0
});

test("a heading stays in (-180, 180]", () => {
  assert.deepEqual([190, -180, 180, 540, -725].map(heading), [-170, 180, 180, 180, -5]);
});

test("a new gate faces on from the gate before it, clockwise from North", () => {
  const course = with_(["square", 5.5, 4.5]); // straight North of the start
  assert.equal(course.gates[0].yaw_deg, 0);
  assert.equal(headingTo(course, [5.5, 8]), 90); // to its right: East
  assert.equal(headingTo(course, [5.5, 1]), -90);
  assert.equal(headingTo(course, [8.5, 7.3]), 45); // 43 degrees, to the nearest 15
  assert.equal(headingTo(course, [9, 9], 0), 30); // as the first gate: from the start
  assert.equal(newPart(course, "round", [5.5, 7], 0, 20).yaw_deg, 20); // turned in hand
});

test("a gate stays where the room allows its frame", () => {
  const [square] = with_(["square", 5, 5]).gates;
  // Its farthest point from the centre: hypot(0.8 + 0.1, 0.7 + 0.1) = 1.2042 m.
  assert.equal(margin(square), 1.21);
  assert.deepEqual(movedPart(square, [-3, 20], ROOM).center, [1.21, 7.79, -1.5]);
  assert.equal(heightOf(raisedPart(square, 0, ROOM)), 1.21);
  assert.equal(heightOf(raisedPart(square, 9, ROOM)), 2.79);
  assert.equal(margin({ radius: 0.8, thickness: 0.1 }), 0.9);
  // One whose usual height does not leave it room is placed as low as it goes.
  assert.equal(heightOf(newPart(EMPTY, "wide", [7, 4])), 1.62);
});

test("obstacles stand on the floor and rise to the ceiling, not past them", () => {
  const { obstacles } = with_(["crate", 3, 3], ["column", 6, 3], ["beam", 9, 3]);
  const [crate, column, beam] = obstacles;
  assert.deepEqual(heights(crate), [0, 1]);
  assert.deepEqual(heights(column), [0, 4]); // the room's height
  assert.deepEqual(heights(beam).map((v) => snap(v, 0)), [2, 2.3]);
  assert.deepEqual(heights(raisedPart(crate, 8, ROOM)), [3, 4]);
  assert.deepEqual(heights(raisedPart(crate, -1, ROOM)), [0, 1]);
  assert.deepEqual(raisedPart(crate, 1.1, ROOM, 0.25).center, [3, 3, -1.5]);
  assert.deepEqual(raisedPart(EMPTY.start, 2, ROOM), EMPTY.start);
  assert.equal(turnedPart(column, 40), column); // round: it has no heading
  assert.equal(turnedPart(crate, 52, 15).yaw_deg, 45);
  assert.deepEqual(movedPart(EMPTY.start, [2.1, 3.9], ROOM, 0.25).position, [2, 4]);
});

test("every part of the palette can be placed in the middle of the room", () => {
  for (const { id, kind } of PARTS) {
    const part = newPart(EMPTY, id, [7, 4.5]);
    const [low, high] = heights(part);
    assert.ok(low >= 0 && high <= 4, id);
    assert.equal(Boolean(part.thickness), kind === "gate", id);
    assert.deepEqual(placeOf(part), [7, 4.5]);
  }
});

test("copies, removals and the order of flight leave the first course alone", () => {
  const course = with_(["square", 5, 4], ["round", 9, 4], ["wall", 7, 7]);
  const before = JSON.stringify(course);
  const [copied, ref] = duplicated(course, { kind: "gate", index: 1 });
  assert.deepEqual(ref, { kind: "gate", index: 2 });
  assert.deepEqual(placeOf(copied.gates[2]), [11, 4]); // 2 m on, along its heading
  const [walls] = duplicated(course, { kind: "obstacle", index: 0 });
  assert.deepEqual(placeOf(walls.obstacles[1]), [7, 4.5]); // beside: outside at 9.5
  const [turned, moved] = reordered(course, 1, -1);
  assert.equal(turned.gates[0].shape, "circle");
  assert.deepEqual(moved, { kind: "gate", index: 0 });
  assert.equal(reordered(course, 1, 1)[0], course); // the last stays last
  assert.equal(removed(course, { kind: "gate", index: 0 }).gates[0].shape, "circle");
  assert.equal(removed(course, { kind: "start", index: 0 }), course);
  const start = { position: [2, 2], yaw_deg: 0 };
  assert.deepEqual(withPart(course, { kind: "start", index: 0 }, start).start, start);
  assert.equal(partOf(course, { kind: "gate", index: 7 }), null);
  assert.equal(JSON.stringify(course), before);
});

test("undo and redo walk the steps; a new step forgets what was undone", () => {
  const [a, b, c] = [1, 2, 3].map((n) => ({ ...EMPTY, name: String(n) }));
  let h = step(step(history(a), b), c);
  assert.equal(step(h, { ...c }), h); // the same course is no step
  h = undone(undone(h));
  assert.equal(h.now, a);
  assert.equal(undone(h), h);
  assert.equal(redone(redone(h)).now, c);
  h = step(redone(h), a);
  assert.deepEqual([h.now, h.past, h.future], [a, [a, b], []]);
  assert.equal(redone(h), h);
  for (let k = 0; k < KEPT + 5; k++) h = step(h, { ...EMPTY, name: `n${k}` });
  assert.equal(h.past.length, KEPT);
});

test("problems name the parts as the page does", () => {
  const course = with_(["square", 5, 4], ["round", 9, 4], ["crate", 7, 7], ["column", 3, 3]);
  const told = problem(course, "gates[1]: obstacles[1] is in its way (within 0.5 m of its opening)");
  assert.equal(told.words, "Gate 2: Column 2 is in its way (within 0.5 m of its opening)");
  assert.deepEqual(told.refs, [{ kind: "gate", index: 1 }, { kind: "obstacle", index: 1 }]);
  const start = problem(course, "start.position: inside obstacles[0]");
  assert.equal(start.words, "Start: inside Box 1");
  assert.deepEqual(start.refs.map((r) => r.kind), ["start", "obstacle"]);
  const wall = "gates[0]: the frame does not fit in the room (NED: z points down, so z = -1.5)";
  assert.equal(problem(course, wall).words, "Gate 1: too close to a wall, the floor or the ceiling");
  assert.equal(nameOf(course, null), "Room");
});
