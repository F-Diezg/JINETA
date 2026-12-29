// The recordings on screen (phase 13's viewer, moved to the new page in phase
// 18): every frame, the player moves on, the drones are placed and their paths
// drawn up to where they are, the earlier recordings' laps fade as trails.
//
// This part works on three.js objects directly, not through React: 64 drones
// placed 60 times a second would make React draw the page again 60 times a
// second for nothing. React draws what changes seldom (the course, the
// panels); the Engine is told the scene, camera and controls once, and
// `tick(dt)` is called every frame.
//
// Drawn in NED, as the simulator computes: x North, y East, z down. A drone is
// drawn from its 3D model when one fits its shape (tribuna/models, phase 18:
// the .glb is in the drone's body axes, FRD from its centre of mass); from its parts
// when it was built from them in the hangar (parts/, phase 22b); else from its shape
// as before (body and arms, rotor discs turning each way).

import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { Line2 } from "three/addons/lines/Line2.js";
import { LineGeometry } from "three/addons/lines/LineGeometry.js";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";

import {
  ENDING_WORDS,
  TRAILS,
  describe,
  ending,
  result,
  threeQuaternion,
} from "./playback.js";
import { DETAIL, assembled, detailOf } from "./parts/drone.js";
import { surface } from "./scene/Course.jsx";
import { view } from "./store.js";
import { COLORS } from "./theme.js";

export const SPIN = 40; // [rad/s] the propellers' turn as drawn (a real one aliases)
const FOLLOW = 3.5; // [m] from the camera to the drone it follows

// ---- the drones' looks ---------------------------------------------------------------

const material = {
  frame: new THREE.MeshStandardMaterial({ color: 0xdfe5ee, roughness: 0.5, flatShading: true }),
  ccw: new THREE.MeshStandardMaterial({
    color: 0xff7a45,
    transparent: true,
    opacity: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  }),
  cw: new THREE.MeshStandardMaterial({
    color: 0x45b7ff,
    transparent: true,
    opacity: 0.55,
    side: THREE.DoubleSide,
    depthWrite: false,
  }),
  hitbox: new THREE.MeshStandardMaterial({
    color: 0xf3c623,
    transparent: true,
    opacity: 0.3,
    depthWrite: false,
  }),
  crash: new THREE.MeshStandardMaterial({
    color: COLORS.crashed,
    emissive: COLORS.crashed,
    emissiveIntensity: 0.6,
  }),
};
const crashBall = new THREE.SphereGeometry(0.09, 16, 12);

const loader = new GLTFLoader();
const models = new Map(); // file -> the loaded model's scene (or null while it comes)

/** A drone's 3D model, loaded once (null until it has arrived). */
export function model(file) {
  if (!models.has(file)) {
    models.set(file, null);
    loader.load(
      file,
      (gltf) => {
        gltf.scene.traverse((part) => {
          if (part.isMesh) part.castShadow = true;
        });
        models.set(file, gltf.scene);
      },
      undefined,
      () => models.delete(file),
    );
  }
  return models.get(file);
}

/** The body of a drone: its parts, as closely as `detail` says, or a copy of its
 * model, either sharing its meshes and with its rotors' nodes to spin; or its
 * shape's meshes when it has neither. */
export function body(data, detail = DETAIL.close) {
  const group = new THREE.Group();
  const rotors = [];
  let modelName = null;
  const loaded = data.model ? model(data.model.file) : null;
  const copy = data.look ? assembled(data.look, detail) : loaded?.clone(true);
  if (copy) {
    group.add(copy);
    modelName = data.look ? "parts" : data.model.name;
    for (let k = 0; ; k++) {
      const rotor = copy.getObjectByName(`rotor_${k}`);
      if (!rotor) break;
      rotors.push(rotor);
    }
  } else {
    for (const part of ["frame", "ccw", "cw"]) {
      const mesh = new THREE.Mesh(surface(data[part]), material[part]);
      mesh.castShadow = true;
      group.add(mesh);
    }
  }
  const hitbox = new THREE.Mesh(surface(data.hitbox, true), material.hitbox);
  hitbox.visible = false;
  group.add(hitbox);
  return { group, rotors, spins: data.spins ?? [], hitbox, model: modelName };
}

/** A path's points as the flat list a line takes (a line needs two). */
function flat(points) {
  const list = points.length > 1 ? points : [points[0], points[0]];
  return list.flat();
}

function disposeLine(line) {
  line.geometry.dispose();
}

// ---- the engine ---------------------------------------------------------------------

export class Engine {
  constructor(feed) {
    this.feed = feed;
    this.root = new THREE.Group(); // the drones, their paths, trails and plan
    this.root.name = "recordings";
    this.drones = []; // on screen
    this.droneKey = ""; // their drone's id, and whether its model was there
    this.trails = [];
    this.plan = null;
    this.shown = ""; // what the drones and trails were drawn for
    this.ready = false; // whether the last frame drew the recording's drones
    this.frame = null; // the player's last frame (where every drone is)
    this.spin = 0; // [rad] the propellers' angle as drawn
    this.filmView = null; // a film's camera for the next frame (phase 17)
    this.filming = false; // a film steps the clock itself (Scene's <Film>)
    this.drawnCourse = null; // the id of the course React has drawn
    this.camera = null;
    this.controls = null;
    this.room = ""; // the room's size on screen (the camera is placed again when it changes)
    this.tip = new THREE.Vector3();
    this.chase = new THREE.Vector3();
  }

  /** The scene's camera and orbit controls, once they exist. */
  attach(camera, controls) {
    this.camera = camera;
    this.controls = controls;
  }

  // ---- drawing a recording ----

  makeDrone(data, detail) {
    const made = body(data, detail);
    const pathMaterial = new LineMaterial({
      color: COLORS.flying,
      linewidth: 2.5,
      transparent: true,
    });
    const path = new Line2(new LineGeometry(), pathMaterial);
    const tip = new Line2(new LineGeometry().setPositions([0, 0, 0, 0, 0, 0]), pathMaterial);
    tip.frustumCulled = false;
    const crash = new THREE.Mesh(crashBall, material.crash);
    made.group.name = "drone";
    this.root.add(made.group, path, tip, crash);
    return { ...made, path, tip, crash, pathMaterial, points: null };
  }

  removeDrone(drone) {
    this.root.remove(drone.group, drone.path, drone.tip, drone.crash);
    disposeLine(drone.path);
    disposeLine(drone.tip);
    drone.pathMaterial.dispose();
  }

  clearTrails() {
    for (const trail of this.trails) {
      this.root.remove(trail.line, trail.crash);
      disposeLine(trail.line);
      trail.line.material.dispose();
      trail.crash.material.dispose();
    }
    this.trails = [];
  }

  drawTrails() {
    this.clearTrails();
    for (const trail of this.feed.player.trails(TRAILS)) {
      const color = COLORS[trail.status] ?? COLORS.timeout;
      const line = new Line2(
        new LineGeometry().setPositions(flat(trail.points)),
        new LineMaterial({
          color,
          linewidth: 1.6,
          transparent: true,
          opacity: trail.opacity,
          depthWrite: false,
        }),
      );
      line.name = "trail";
      const crash = new THREE.Mesh(
        crashBall,
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: trail.opacity }),
      );
      crash.visible = trail.crashPoint !== null;
      if (trail.crashPoint) crash.position.fromArray(trail.crashPoint);
      crash.scale.setScalar(0.7);
      this.root.add(line, crash);
      this.trails.push({ line, crash });
    }
  }

  /** The teacher's planned path (phase 17): a dashed line, or none. */
  drawPlan(points) {
    if (this.plan) {
      this.root.remove(this.plan);
      disposeLine(this.plan);
      this.plan.material.dispose();
      this.plan = null;
    }
    if (!points || points.length < 2) return;
    this.plan = new Line2(
      new LineGeometry().setPositions(points.flat()),
      new LineMaterial({
        color: COLORS.plan,
        linewidth: 1.4,
        dashed: true,
        dashSize: 0.18,
        gapSize: 0.12,
        transparent: true,
        opacity: 0.75,
        depthWrite: false,
      }),
    );
    this.plan.name = "plan";
    this.plan.computeLineDistances();
    this.root.add(this.plan);
  }

  /** The drones for the recording being played, once it, its drone and its
   * drone's model (if it has one) have arrived: one per lap on the course,
   * each path laid out whole (only the part flown is drawn). */
  layOut(recording, frame) {
    const player = this.feed.player;
    const entry = player.current;
    const data = this.feed.drone(entry.shape, player.index);
    if (!data) return false;
    if (data.model && !model(data.model.file)) return false;
    // Its parts are drawn more lightly the more drones there are (detailOf).
    const count = frame.drones.length;
    const details = data.look ? frame.drones.map((_, k) => detailOf(k, count)).join("") : "";
    const key = `${entry.shape}|${data.model ? data.model.file : ""}|${details}`;
    if (this.droneKey !== key) {
      this.drones.forEach((drone) => this.removeDrone(drone));
      this.drones = [];
      this.droneKey = key;
    }
    while (this.drones.length < frame.drones.length) {
      const k = this.drones.length;
      this.drones.push(this.makeDrone(data, detailOf(k, count)));
    }
    while (this.drones.length > frame.drones.length) this.removeDrone(this.drones.pop());
    frame.drones.forEach((drone, k) => {
      const lap = recording.laps[drone.lap];
      const shown = this.drones[k];
      shown.points = lap.positions;
      shown.path.geometry.dispose();
      shown.path.geometry = new LineGeometry().setPositions(flat(lap.positions));
      // The first lap (the mean action: the policy as it would fly) stands out.
      shown.pathMaterial.linewidth = k === 0 ? 3 : 1.6;
      shown.pathMaterial.opacity = k === 0 ? 1 : 0.6;
    });
    this.drawTrails();
    this.drawPlan(recording.paths ? recording.paths[player.course] : null);
    return true;
  }

  /** Every drone where the frame says, its path drawn up to it. */
  place(frame, dt) {
    const { hitbox } = view.get();
    this.spin = (this.spin + SPIN * dt) % (2 * Math.PI);
    frame.drones.forEach((drone, k) => {
      const shown = this.drones[k];
      if (!shown) return;
      shown.group.position.fromArray(drone.position);
      shown.group.quaternion.fromArray(threeQuaternion(drone.attitude));
      shown.hitbox.visible = hitbox && k === 0;
      // A propeller turns while its lap flies. Seen from above (from -z),
      // counter-clockwise (spin +1) is a negative turn about z (down).
      const flying = !drone.ended && drone.status !== "standing";
      shown.rotors.forEach((rotor, r) => {
        rotor.rotation.z = flying ? -(shown.spins[r] ?? 1) * this.spin : 0;
      });
      // The path: the samples behind the drone, and a last piece to it.
      shown.path.geometry.instanceCount = Math.max(drone.before - 1, 0);
      shown.tip.visible = !drone.ended && drone.before > 0;
      if (shown.tip.visible) {
        this.tip.fromArray(shown.points[drone.before - 1]);
        const ends = shown.tip.geometry.attributes.instanceStart.data;
        ends.array.set([this.tip.x, this.tip.y, this.tip.z, ...drone.position]);
        ends.needsUpdate = true;
      }
      const color = drone.ended ? (COLORS[drone.status] ?? COLORS.timeout) : COLORS.flying;
      shown.pathMaterial.color.setHex(color);
      shown.crash.visible = drone.crashPoint !== null;
      if (drone.crashPoint) shown.crash.position.fromArray(drone.crashPoint);
    });
  }

  /** One frame: the player moved on by dt [s] of wall time (once the
   * recording is drawn), the drones placed, the camera moved. */
  tick(dt) {
    const feed = this.feed;
    const player = feed.player;
    let ready = false;
    if (player.entries.length) {
      const recording = feed.whole(player.index);
      feed.whole(player.index + 1); // the next one, ready when it is its turn
      const entry = player.current;
      const id = entry.courses[player.course].id;
      const course = feed.course(id, player.index, player.course);
      if (course && view.get().course !== course) view.set({ course });
      let frame = player.frame(recording);
      const key = `${player.index}|${player.course}|${recording ? 1 : 0}|${feed.keys[player.index]}`;
      if (recording && course) {
        ready = key === this.shown || this.layOut(recording, frame);
        if (ready) this.shown = key;
      }
      if (ready) {
        player.advance(dt, true);
        // On to the next recording (or course): drawn once its laps are here.
        const same = `${player.index}|${player.course}` === key.split("|", 2).join("|");
        frame = player.frame(same ? recording : null);
        if (same) this.place(frame, dt);
        else ready = false;
      }
      this.frame = frame;
    }
    for (const drone of this.drones) drone.group.visible = ready;
    if (this.plan) this.plan.visible = ready && view.get().plan;
    this.ready = ready;
    this.chaseCamera();
    if (this.filmView && this.camera) {
      this.camera.position.fromArray(this.filmView.position);
      this.controls.target.fromArray(this.filmView.target);
    }
    return ready;
  }

  // ---- the camera ----

  /** The part of the window the panels leave free [px]. */
  freeArea(width, height) {
    if (!view.get().panels) return { left: 0, right: width, top: 0, bottom: height };
    const box = (id) => document.getElementById(id)?.getBoundingClientRect();
    const hud = box("hud");
    const charts = box("charts");
    const top = box("top");
    return {
      left: hud ? hud.right + 12 : 0,
      right: charts && charts.width > 0 ? charts.left - 12 : width,
      top: top ? top.bottom + 12 : 0,
      bottom: height - 40,
    };
  }

  /** The middle of the view in the space the panels leave free: the camera's
   * view is shifted, not cut. */
  fit(width, height) {
    const camera = this.camera;
    if (!camera) return;
    const free = this.freeArea(width, height);
    if (view.get().panels && free.right > free.left && free.bottom > free.top) {
      const middle = [(free.left + free.right) / 2, (free.top + free.bottom) / 2];
      camera.setViewOffset(width, height, width / 2 - middle[0], height / 2 - middle[1], width, height);
    } else {
      camera.clearViewOffset();
    }
    camera.updateProjectionMatrix();
  }

  /** The whole room in view: from the server's overview camera (its direction
   * and focus), moved nearer or farther until the room's eight corners just
   * fit in the free part of the window. */
  overview(width, height) {
    const course = view.get().course;
    const { camera, controls } = this;
    if (!course || !camera || !controls) return;
    camera.position.fromArray(course.camera.position);
    controls.target.fromArray(course.camera.focus);
    const [length, wide, tall] = course.room;
    const free = this.freeArea(width, height);
    const middle = [(free.left + free.right) / 2, (free.top + free.bottom) / 2];
    const half = [(free.right - free.left) / 2, (free.bottom - free.top) / 2];
    const corner = new THREE.Vector3();
    for (let pass = 0; pass < 6; pass++) {
      camera.lookAt(controls.target);
      camera.updateMatrixWorld();
      let worst = 0;
      for (const x of [0, length])
        for (const y of [0, wide])
          for (const z of [0, -tall]) {
            corner.set(x, y, z).project(camera);
            const px = ((corner.x + 1) / 2) * width;
            const py = ((1 - corner.y) / 2) * height;
            worst = Math.max(worst, Math.abs(px - middle[0]) / half[0], Math.abs(py - middle[1]) / half[1]);
          }
      const away = camera.position.clone().sub(controls.target);
      camera.position.copy(controls.target).add(away.multiplyScalar(worst));
    }
    controls.update();
  }

  /** Follow the first drone (keeping the direction the camera looks from, at
   * FOLLOW of it), or stop following; false when there is no drone. */
  startFollowing() {
    const first = this.drones[0];
    if (!first || !this.camera) return false;
    const away = this.camera.position.clone().sub(this.controls.target).setLength(FOLLOW);
    this.controls.target.copy(first.group.position);
    this.camera.position.copy(first.group.position).add(away);
    return true;
  }

  chaseCamera() {
    if (!view.get().follow || !this.drones[0] || !this.controls) return;
    this.chase.copy(this.drones[0].group.position).sub(this.controls.target);
    this.controls.target.add(this.chase);
    this.camera.position.add(this.chase);
  }

  // ---- what the panels show ----

  /** The panels' words and numbers now (they read it a few times a second). */
  snapshot() {
    const feed = this.feed;
    const player = feed.player;
    const entry = player.current;
    const frame = this.frame;
    const laps = frame
      ? frame.drones.map((drone) => ({
          label: drone.label,
          state: drone.ended ? drone.status : "flying",
          result: result(drone),
        }))
      : [];
    const counts = {};
    for (const lap of entry ? player.laps() : []) {
      const end = ending(lap);
      counts[end] = (counts[end] ?? 0) + 1;
    }
    const finishedTimes = player
      .laps()
      .filter((lap) => lap.status === "finished" && Number.isFinite(lap.lap_time))
      .map((lap) => lap.lap_time);
    return {
      version: feed.version,
      course: player.course,
      total: player.entries.length,
      index: player.index,
      steps: entry ? entry.steps : 0,
      lines: describe(player, player.entries.length, feed.stages[player.index] ?? ""),
      source: feed.source,
      t: player.t,
      duration: player.duration(),
      paused: player.paused,
      speed: player.speed,
      laps,
      loading: Boolean(frame && !frame.drones.length),
      counts: Object.entries(counts).map(([state, n]) => ({
        state,
        n,
        words: ENDING_WORDS[state] ?? state,
      })),
      meanTime: finishedTimes.length
        ? finishedTimes.reduce((a, b) => a + b, 0) / finishedTimes.length
        : null,
      errors: [
        ...(feed.lost ? ["the server does not answer"] : []),
        ...feed.errors.map((e) => `skipped: ${e}`),
      ],
    };
  }
}
