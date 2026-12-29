// The course being drawn, in 3D (phase 21): the room, the parts, the handles of
// the selected one, the part of the palette in hand, the teacher's path and the
// drones that flew it. Drawn in NED like the viewer (up is -z).
//
// Dragging: a pointer is a ray from the camera into the room. A part moves on the
// horizontal plane it was grabbed at, so it stays under the pointer; it rises
// along its vertical, on the upright plane that faces the camera; it turns about
// its middle, on its horizontal plane. The pointer is captured while it drags: it
// may leave the part, and the orbit controls wait.

import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { body, model, SPIN } from "../engine.js";
import { detailOf } from "../parts/drone.js";
import { ending, poseAt, threeQuaternion } from "../playback.js";
import { NumberLabel, Walls } from "../scene/Course.jsx";
import { Sun, UP } from "../scene/Scene.jsx";
import { useStore } from "../store.js";
import { COLORS, css } from "../theme.js";
import {
  DEG,
  heightOf,
  heights,
  middleOf,
  movedPart,
  newPart,
  placeOf,
  problem,
  raisedPart,
  same,
  solids,
  turnedPart,
} from "./course.js";
import { TURN, actions, alter, drawn, drop, editor, place } from "./editor.js";

const CLICK = 5; // [px] a pointer may move and still be a click
const REST = 1.5; // [s] between two showings of a flight

// ---- the parts -----------------------------------------------------------------------

function Solid({ solid, children }) {
  if (solid.box) {
    return (
      <mesh position={solid.at} castShadow receiveShadow>
        <boxGeometry args={solid.box} />
        {children}
      </mesh>
    );
  }
  if (solid.column) {
    const [radius, height] = solid.column;
    return (
      // three.js's cylinder stands along y; the room's vertical is z.
      <mesh position={solid.at} rotation={[Math.PI / 2, 0, 0]} castShadow receiveShadow>
        <cylinderGeometry args={[radius, radius, height, 40]} />
        {children}
      </mesh>
    );
  }
  const [radius, tube] = solid.ring;
  return (
    // three.js's torus lies in x-y; a gate's opening is in y-z.
    <mesh position={solid.at} rotation={[0, Math.PI / 2, 0]} castShadow>
      <torusGeometry args={[radius, tube, 14, 56]} />
      {children}
    </mesh>
  );
}

/** A part of the course. `look`: "plain", "chosen", "wrong" or "ghost". */
function Part({ part, label = null, look = "plain", ...handlers }) {
  const gate = Boolean(part.thickness);
  const base = gate ? COLORS.gate : COLORS.obstacle;
  const color = look === "wrong" ? COLORS.crashed : base;
  const ghost = look === "ghost";
  const material = (
    <meshStandardMaterial
      color={color}
      emissive={color}
      emissiveIntensity={look === "chosen" ? 0.65 : look === "wrong" ? 0.45 : gate ? 0.18 : 0.05}
      roughness={0.55}
      transparent={ghost}
      opacity={ghost ? 0.55 : 1}
    />
  );
  const [x, y] = placeOf(part);
  const z = part.center ? part.center[2] : part.base[2];
  const [low, high] = heights(part);
  const across = gate ? 2 * (part.radius ?? part.width / 2) : 0;
  const tall = gate ? 2 * (part.radius ?? part.height / 2) : 0;
  return (
    <group name={gate ? "gate" : "obstacle"} {...handlers}>
      <group position={[x, y, z]} rotation={[0, 0, (part.yaw_deg ?? 0) * DEG]}>
        {solids(part).map((solid, k) => (
          <Solid key={k} solid={solid}>
            {material}
          </Solid>
        ))}
        {gate && (
          <>
            {/* The opening takes the pointer too: a frame is thin. */}
            <mesh>
              <boxGeometry args={[0.04, across, tall]} />
              <meshBasicMaterial color={color} transparent opacity={0.06} depthWrite={false} />
            </mesh>
            {/* The way through it. */}
            <mesh position={[0.28, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
              <coneGeometry args={[0.09, 0.26, 20]} />
              {material}
            </mesh>
            <mesh position={[0.02, 0, 0]} rotation={[0, 0, -Math.PI / 2]}>
              <cylinderGeometry args={[0.025, 0.025, 0.36, 10]} />
              {material}
            </mesh>
          </>
        )}
      </group>
      {label && (
        <NumberLabel text={label} color={css(color)} position={[x, y, -high - 0.35]} />
      )}
      {gate && low > 0.02 && (
        <Line
          points={[[x, y, -low], [x, y, 0]]}
          color={css(color)}
          lineWidth={1}
          transparent
          opacity={0.35}
          raycast={() => null}
        />
      )}
    </group>
  );
}

/** Where a drone stands and which way it faces. */
function Start({ start, look, drone, ...handlers }) {
  const [x, y] = start.position;
  const color = look === "wrong" ? COLORS.crashed : look === "chosen" ? COLORS.flying : COLORS.start;
  const holder = useRef(null);
  const built = useRef(null);
  useFrame(() => {
    // Its 3D model, once it has arrived.
    const data = drone?.shape;
    if (!data || built.current?.data === data || !holder.current) return;
    if (data.model && !model(data.model.file)) return;
    holder.current.clear();
    const { group } = body(data);
    holder.current.add(group);
    built.current = { data };
  });
  return (
    <group name="start" position={[x, y, 0]} rotation={[0, 0, start.yaw_deg * DEG]} {...handlers}>
      <mesh position={[0, 0, -0.006]} rotation={[Math.PI, 0, 0]}>
        <circleGeometry args={[0.45, 48]} />
        <meshBasicMaterial color={color} transparent opacity={0.14} depthWrite={false} />
      </mesh>
      <mesh position={[0, 0, -0.008]}>
        <ringGeometry args={[0.41, 0.45, 48]} />
        <meshBasicMaterial color={color} side={THREE.DoubleSide} />
      </mesh>
      <mesh position={[0.62, 0, -0.02]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.09, 0.22, 3]} />
        <meshBasicMaterial color={color} />
      </mesh>
      <group ref={holder} position={[0, 0, -(drone?.rest ?? 0)]} />
    </group>
  );
}

// ---- dragging ------------------------------------------------------------------------

const plane = new THREE.Plane();
const hit = new THREE.Vector3();
const facing = new THREE.Vector3();

/** Where a ray meets the horizontal plane at z (null: it does not). */
function onLevel(ray, z) {
  plane.set(new THREE.Vector3(0, 0, 1), -z);
  return ray.intersectPlane(plane, hit) ? [hit.x, hit.y] : null;
}

/** How high (z) a ray passes a vertical line at [x, y], on the upright plane that
 * faces the camera there. */
function onVertical(ray, [x, y]) {
  facing.copy(ray.direction).setZ(0);
  if (facing.lengthSq() < 1e-6) return null; // looking straight down
  plane.setFromNormalAndCoplanarPoint(facing.normalize(), new THREE.Vector3(x, y, 0));
  return ray.intersectPlane(plane, hit) ? hit.z : null;
}

/** The handlers of something that drags the selected part: `grab(event)` gives
 * the function that follows the pointer's ray (or null). */
function useDrag(grab) {
  const controls = useThree((state) => state.controls);
  const follow = useRef(null);
  const free = () => {
    if (controls) controls.enabled = true;
    follow.current = null;
  };
  return {
    onPointerDown: (event) => {
      if (event.button !== 0 || editor.get().placing) return;
      event.stopPropagation();
      const next = grab(event);
      if (!next) return;
      follow.current = { next, x: event.clientX, y: event.clientY, moved: false };
      event.target.setPointerCapture(event.pointerId);
      if (controls) controls.enabled = false;
    },
    onPointerMove: (event) => {
      const now = follow.current;
      if (!now) return;
      event.stopPropagation();
      const far = Math.hypot(event.clientX - now.x, event.clientY - now.y);
      if (!now.moved && far < CLICK) return; // a click moves nothing
      now.moved = true;
      now.next(event);
    },
    onPointerUp: (event) => {
      if (!follow.current) return;
      event.stopPropagation();
      free();
      drop();
    },
    onLostPointerCapture: () => {
      if (!follow.current) return;
      free();
      drop();
    },
    onClick: (event) => {
      if (!editor.get().placing) event.stopPropagation(); // not the floor's
    },
  };
}

const stepOf = (event) => (event.altKey ? 0 : editor.get().grid); // Alt: free

/** Select a part and drag it over the floor plan. */
function useMove(ref) {
  return useDrag((event) => {
    actions.select(ref);
    const level = event.point.z;
    const from = onLevel(event.ray, level);
    const course = editor.get().h.now;
    const part =
      ref.kind === "start" ? course.start : course[`${ref.kind}s`][ref.index];
    const [x, y] = placeOf(part);
    if (!from) return null;
    const [dx, dy] = [x - from[0], y - from[1]];
    return (now) => {
      const at = onLevel(now.ray, level);
      if (at)
        alter((p, c) => movedPart(p, [at[0] + dx, at[1] + dy], c.room.size, stepOf(now)), true);
    };
  });
}

function Handles({ part }) {
  const middle = middleOf(part);
  const [x, y] = middle;
  const [, high] = heights(part);
  const raise = useDrag((event) => {
    const from = onVertical(event.ray, [x, y]);
    const height = heightOf(part);
    if (from === null) return null;
    return (now) => {
      const z = onVertical(now.ray, [x, y]);
      if (z !== null)
        alter((p, c) => raisedPart(p, height + from - z, c.room.size, stepOf(now)), true);
    };
  });
  const turn = useDrag(() => (now) => {
    const at = onLevel(now.ray, middle[2]);
    if (!at) return;
    const deg = Math.atan2(at[1] - y, at[0] - x) / DEG;
    alter((p) => turnedPart(p, deg, now.altKey ? 1 : TURN), true);
  });
  const turns = part.yaw_deg !== undefined;
  const rises = !part.position;
  const half = part.radius ?? Math.hypot(...(part.size ?? [part.width ?? 0.9]).slice(0, 2)) / 2;
  const reach = half + 0.45;
  const yaw = (part.yaw_deg ?? 0) * DEG;
  const white = <meshBasicMaterial color={COLORS.flying} depthTest={false} transparent />;
  return (
    <group>
      {turns && (
        <>
          <mesh position={middle} renderOrder={5} raycast={() => null}>
            <ringGeometry args={[reach - 0.012, reach + 0.012, 72]} />
            <meshBasicMaterial
              color={COLORS.flying}
              side={THREE.DoubleSide}
              depthTest={false}
              transparent
              opacity={0.5}
            />
          </mesh>
          <mesh
            name="turn"
            renderOrder={6}
            position={[x + reach * Math.cos(yaw), y + reach * Math.sin(yaw), middle[2]]}
            {...turn}
          >
            <sphereGeometry args={[0.13, 20, 14]} />
            {white}
          </mesh>
        </>
      )}
      {rises && (
        <group position={[x, y, -high - 0.85]} {...raise}>
          <mesh name="raise" rotation={[-Math.PI / 2, 0, 0]} position={[0, 0, -0.17]} renderOrder={6}>
            <coneGeometry args={[0.13, 0.26, 20]} />
            {white}
          </mesh>
          <mesh rotation={[Math.PI / 2, 0, 0]} position={[0, 0, 0.17]} renderOrder={6}>
            <coneGeometry args={[0.13, 0.26, 20]} />
            {white}
          </mesh>
        </group>
      )}
    </group>
  );
}

function Moving({ target, children }) {
  return children(useMove(target));
}

// ---- the room ------------------------------------------------------------------------

function Room({ room }) {
  const [length, width, height] = room;
  const { grid, edges } = useMemo(() => {
    const lines = [];
    for (let x = 0; x < length; x++) lines.push([x, 0, 0], [x, width, 0]);
    for (let y = 0; y < width; y++) lines.push([0, y, 0], [length, y, 0]);
    lines.push([length, 0, 0], [length, width, 0], [0, width, 0], [length, width, 0]);
    const box = [];
    for (const z of [0, -height]) {
      const c = [[0, 0, z], [length, 0, z], [length, width, z], [0, width, z]];
      c.forEach((corner, k) => box.push(corner, c[(k + 1) % 4]));
    }
    for (const [x, y] of [[0, 0], [length, 0], [length, width], [0, width]])
      box.push([x, y, 0], [x, y, -height]);
    return { grid: lines, edges: box };
  }, [length, width, height]);

  const over = (event) => {
    const { placing } = editor.get();
    if (placing) editor.set({ placing: { ...placing, at: [event.point.x, event.point.y] } });
  };
  return (
    <group>
      <mesh
        name="floor"
        rotation={[Math.PI, 0, 0]}
        position={[length / 2, width / 2, 0.004]}
        receiveShadow
        onPointerMove={over}
        onPointerOut={() => {
          const { placing } = editor.get();
          if (placing) editor.set({ placing: { ...placing, at: null } });
        }}
        onPointerUp={(event) => {
          if (editor.get().placing?.held) place([event.point.x, event.point.y]);
        }}
        onClick={(event) => {
          if (event.delta > CLICK) return; // it turned the view
          if (editor.get().placing) place([event.point.x, event.point.y], event.shiftKey);
          else actions.select(null);
        }}
      >
        <planeGeometry args={[length, width]} />
        <meshStandardMaterial color={COLORS.floor} roughness={1} />
      </mesh>
      {/* First of all that is transparent: the labels are not behind them. */}
      <group renderOrder={-1}>
        <Walls length={length} width={width} height={height} />
      </group>
      <Line points={grid} segments color={COLORS.grid} lineWidth={1} />
      <Line points={edges} segments color={COLORS.edges} lineWidth={1.5} />
    </group>
  );
}

/** The teacher's path, or the straight way through the gates while there is none. */
function Route({ course, path }) {
  const points =
    path ??
    [[...course.start.position, -0.05], ...course.gates.map((gate) => gate.center)];
  if (points.length < 2) return null;
  return (
    <Line
      key={path ? "plan" : `way${points.length}`}
      name="route"
      points={points}
      color={path ? COLORS.plan : COLORS.edges}
      lineWidth={path ? 2 : 1.2}
      dashed
      dashSize={0.18}
      gapSize={0.12}
      transparent
      opacity={path ? 0.85 : 0.6}
    />
  );
}

// ---- the flight ------------------------------------------------------------------------

function Flight({ laps, shape }) {
  const root = useRef(null);
  const clock = useRef(0);
  const drones = useRef(null);
  const end = Math.max(...laps.map((lap) => lap.times.at(-1)));
  useFrame((_, delta) => {
    if (!drones.current) {
      if (shape.model && !model(shape.model.file)) return;
      drones.current = laps.map((_, k) => body(shape, detailOf(k, laps.length)));
      root.current.add(...drones.current.map((drone) => drone.group));
    }
    clock.current += Math.min(delta, 0.1);
    if (clock.current > end + REST) clock.current = 0;
    drones.current.forEach((drone, k) => {
      const { position, attitude } = poseAt(laps[k], clock.current);
      drone.group.position.fromArray(position);
      drone.group.quaternion.fromArray(threeQuaternion(attitude));
      drone.rotors.forEach((rotor, r) => {
        rotor.rotation.z = -(drone.spins[r] ?? 1) * ((SPIN * clock.current) % (2 * Math.PI));
      });
    });
  });
  return (
    <group name="flight">
      <group ref={root} />
      {laps.map((lap, k) => (
        <Line
          key={k}
          points={lap.positions}
          color={COLORS[ending(lap)] ?? COLORS.timeout}
          lineWidth={1.4}
          transparent
          opacity={0.4}
        />
      ))}
      {laps
        .filter((lap) => lap.crash_point)
        .map((lap, k) => (
          <mesh key={`x${k}`} position={lap.crash_point}>
            <sphereGeometry args={[0.09, 16, 12]} />
            <meshBasicMaterial color={COLORS.crashed} />
          </mesh>
        ))}
    </group>
  );
}

// ---- the camera -------------------------------------------------------------------------

/** The whole room in the part of the window the panels leave free. */
function Camera({ room, free }) {
  const camera = useThree((state) => state.camera);
  const controls = useThree((state) => state.controls);
  const getState = useThree((state) => state.get);
  const size = useThree((state) => state.size);
  const asked = useStore(editor, (s) => s.overview);

  useLayoutEffect(() => {
    // The view shifted so that its middle is the free part's.
    camera.setViewOffset(
      size.width,
      size.height,
      (free.right - free.left) / 2,
      (free.bottom - free.top) / 2,
      size.width,
      size.height,
    );
  }, [camera, size, free]);
  useLayoutEffect(() => {
    if (!controls) return;
    const { width, height } = getState().size;
    const [length, wide, tall] = room;
    controls.target.set(length / 2, wide / 2, asked.top ? 0 : -tall / 3);
    const away = new THREE.Vector3(...(asked.top ? [0, 0.001, -1] : [-0.12, 0.75, -0.8]));
    camera.position.copy(controls.target).addScaledVector(away.normalize(), 20);
    const half = [(width - free.left - free.right) / 2, (height - free.top - free.bottom) / 2];
    const middle = [free.left + half[0], free.top + half[1]];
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
            worst = Math.max(
              worst,
              Math.abs(px - middle[0]) / half[0],
              Math.abs(py - middle[1]) / half[1],
            );
          }
      const from = camera.position.clone().sub(controls.target);
      camera.position.copy(controls.target).addScaledVector(from, worst);
    }
    controls.update();
    // The room's size does not move the camera while it is being changed.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera, controls, asked]);

  useEffect(() => {
    // What the keys and the tests need of the camera.
    window.pista = {
      get: editor.get,
      drawn: () => drawn(editor.get()),
      pixel: (...point) => {
        const p = new THREE.Vector3(...point).project(camera);
        const box = getState().gl.domElement.getBoundingClientRect();
        return [box.left + ((p.x + 1) / 2) * box.width, box.top + ((1 - p.y) / 2) * box.height];
      },
      camera: () => camera.position.toArray(),
      /** The floor's axis nearest to the screen's right: [north, east]. */
      right: () => {
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
        return Math.abs(right.x) >= Math.abs(right.y)
          ? [Math.sign(right.x), 0]
          : [0, Math.sign(right.y)];
      },
    };
    return () => delete window.pista;
  }, [camera, getState]);
  return null;
}

export default function EditorScene({ free }) {
  const state = useStore(editor, (s) => s);
  const { selected, placing, verdict, flight, drone, live } = state;
  const course = drawn(state);
  const room = course.room.size;
  const wrong = live ? [] : (verdict?.problems ?? []).flatMap((text) => problem(course, text).refs);
  const look = (ref) =>
    wrong.some((other) => same(other, ref)) ? "wrong" : same(selected, ref) ? "chosen" : "plain";
  const chosen =
    selected &&
    (selected.kind === "start" ? course.start : course[`${selected.kind}s`][selected.index]);
  const start = { kind: "start", index: 0 };
  return (
    <Canvas
      shadows={{ type: THREE.PCFShadowMap }}
      dpr={[1, 2]}
      camera={{ fov: 32, near: 0.05, far: 1000, up: UP, position: [-8, 12, -10] }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.NeutralToneMapping;
      }}
      onPointerMissed={(event) => {
        if (event.type === "click" && !editor.get().placing) actions.select(null);
      }}
    >
      <color attach="background" args={[COLORS.background]} />
      <hemisphereLight args={[0xffffff, 0x2c2c2c, 1.5]} position={UP} />
      <Sun room={room} />
      <Room room={room} />
      <Moving target={start}>
        {(drag) => <Start start={course.start} look={look(start)} drone={drone} {...drag} />}
      </Moving>
      {["gate", "obstacle"].flatMap((kind) =>
        course[`${kind}s`].map((part, index) => {
          const ref = { kind, index };
          return (
            <Moving key={`${kind}${index}`} target={ref}>
              {(drag) => (
                <Part
                  part={part}
                  look={look(ref)}
                  label={kind === "gate" ? String(index + 1) : null}
                  {...drag}
                />
              )}
            </Moving>
          );
        }),
      )}
      {placing?.at && (
        <Part
          part={newPart(course, placing.id, placing.at, state.grid, placing.turn)}
          look="ghost"
        />
      )}
      {chosen && !flight && <Handles part={chosen} />}
      <Route course={course} path={live ? null : verdict?.path} />
      {flight && drone && <Flight laps={flight.laps} shape={drone.shape} />}
      <OrbitControls
        makeDefault
        enableDamping
        dampingFactor={0.15}
        maxPolarAngle={Math.PI / 2 - 0.03}
        minDistance={1.5}
      />
      <Camera room={room} free={free} />
    </Canvas>
  );
}
