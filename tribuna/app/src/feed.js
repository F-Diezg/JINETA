// What the page knows of the run (phase 13, moved to the new page in phase
// 18): the recordings' summaries in the run's order, asked of the server every
// second (a training still running adds them), the whole recordings near the
// one being played, the courses and drones as the server sends them, the
// training's log. The player (playback.js) plays the summaries.

import { get } from "./api.js";
import { Player, samePrefix } from "./playback.js";

const POLL = 1000; // [ms] between asking the server for new recordings
const KEEP = 16; // whole recordings kept in memory (the others asked again)

export class Feed {
  constructor() {
    this.player = new Player();
    this.source = null; // known after the first poll, even for an empty run
    this.keys = []; // each recording's key (stage and steps), as the server sent them
    this.positions = []; // each recording's place on the run's axis of steps
    this.stages = [];
    this.log = null;
    this.errors = [];
    this.lost = false;
    this.wholes = new Map(); // index -> whole recording (or null while it comes)
    this.courses = new Map(); // course id -> the server's course (or null while it comes)
    this.drones = new Map(); // drone id -> the server's drone (or null while it comes)
    this.version = 0; // goes up when the recordings or the log change
    this.timer = null;
    this.generation = 0;
  }

  start() {
    const generation = ++this.generation;
    const poll = async () => {
      try {
        const known = this.keys.length;
        let data = await get(`/api/poll?known=${known}`);
        if (generation !== this.generation) return;
        if (!samePrefix(this.keys, data.keys)) {
          // The run's order changed (a stage appeared before others): read all again.
          data = await get("/api/poll?known=0");
          if (generation !== this.generation) return;
          this.wholes.clear();
          this.player.reset(data.recordings);
        } else if (data.recordings.length) {
          this.player.add(data.recordings);
        }
        this.source = this.player.entries[0]?.info?.preview ? "preview" : "run";
        if (data.keys.length !== known) this.version++;
        this.keys = data.keys;
        this.positions = data.positions;
        this.stages = data.stages;
        this.errors = data.errors;
        const log = await get("/api/log");
        if (generation !== this.generation) return;
        this.log = log;
        this.lost = false;
      } catch {
        if (generation !== this.generation) return;
        this.lost = true; // the viewer was closed, or the server is busy
      }
      this.version++;
      this.timer = setTimeout(poll, POLL);
    };
    poll();
  }

  stop() {
    this.generation++;
    clearTimeout(this.timer);
  }

  /** The whole recording `index` if it has arrived (else asks for it, and null). */
  whole(index) {
    if (index < 0 || index >= this.player.entries.length) return null;
    if (!this.wholes.has(index)) {
      this.wholes.set(index, null);
      get(`/api/recording?index=${index}`)
        .then((data) => this.wholes.set(index, data))
        .catch(() => this.wholes.delete(index));
      // Keep the ones near the recording being played.
      const here = this.player.index;
      const far = [...this.wholes.keys()].sort((a, b) => Math.abs(b - here) - Math.abs(a - here));
      while (this.wholes.size > KEEP) this.wholes.delete(far.shift());
    }
    return this.wholes.get(index);
  }

  /** The course with this id (asked for from recording `index`), or null. */
  course(id, index, number) {
    if (!this.courses.has(id)) {
      this.courses.set(id, null);
      get(`/api/course?index=${index}&course=${number}`)
        .then((data) => this.courses.set(id, data))
        .catch(() => this.courses.delete(id));
    }
    return this.courses.get(id);
  }

  /** The drone with this id (asked for from recording `index`), or null. */
  drone(id, index) {
    if (!this.drones.has(id)) {
      this.drones.set(id, null);
      get(`/api/drone?index=${index}`)
        .then((data) => this.drones.set(id, data))
        .catch(() => this.drones.delete(id));
    }
    return this.drones.get(id);
  }
}
