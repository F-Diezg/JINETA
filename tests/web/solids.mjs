// The solids the course editor draws for each part of a course read from the
// standard input, as JSON (tests/test_editor.py holds them against the
// simulator's geometry).
import { readFileSync } from "node:fs";

import { solids } from "../../tribuna/app/src/editor/course.js";

const course = JSON.parse(readFileSync(0, "utf8"));
console.log(JSON.stringify([...course.gates, ...course.obstacles].map(solids)));
