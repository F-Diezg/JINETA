// The drone being built, in 3D (phase 22): the solids Python gives, the shelf the
// carried parts are dragged over, and its centre of mass. In the drone's axes, x
// forward, y right and z down, from the middle of its plates; the floor is under
// its legs.

import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { Sun, UP } from "../scene/Scene.jsx";
import { useStore } from "../store.js";
import { COLORS } from "../theme.js";
import { actions, drawn, drop, hangar, moveTo } from "./hangar.js";
import { carried } from "./recipe.js";

const CLICK = 5; // [px] a pointer may move and still be a click
const FLOOR = 2; // [m] of floor shown, a line every 10 cm
const CHOSEN = 0x5188b1; // the theme's steel
const GREYS = {
  frame: 0x59606a,
  arm: 0x474d55,
  leg: 0x474d55,
  motor: 0x9aa0a6,
  propeller: 0xa9aeb3,
  board: 0x6d7a70,
  battery: 0x7d8793,
  load: 0x9c9384,
};

// ---- the parts -----------------------------------------------------------------------

function Shape({ kind, size, upright, children }) {
  if (kind === "box") {
    return (
      <mesh castShadow receiveShadow>
        <boxGeometry args={size} />
        {children}
      </mesh>
    );
  }
  if (kind === "tube") {
    const [length, radius] = size;
    // three.js's cylinder stands along y.
    return (
      <mesh rotation={upright ? [Math.PI / 2, 0, 0] : [0, 0, Math.PI / 2]} castShadow receiveShadow>
        <cylinderGeometry args={[radius, radius, length, 28]} />
        {children}
      </mesh>
    );
  }
  const [radius] = size;
  return (
    <>
      <mesh castShadow>
        <boxGeometry args={[2 * radius, 0.11 * radius, 0.002]} />
        {children}
      </mesh>
      <mesh rotation={[Math.PI, 0, 0]} raycast={() => null}>
        <circleGeometry args={[radius, 64]} />
        <meshBasicMaterial color={GREYS.propeller} transparent opacity={0.09} side={THREE.DoubleSide} depthWrite={false} />
      </mesh>
    </>
  );
}

/** `look`: "plain", "chosen" or "wrong". */
function Part({ solid, look, ...handlers }) {
  const base = GREYS[solid.ref.startsWith("load") ? "load" : solid.ref];
  const color = look === "wrong" ? COLORS.crashed : look === "chosen" ? CHOSEN : base;
  return (
    <group name={solid.ref} position={solid.at} rotation={[0, 0, solid.yaw]} {...handlers}>
      <Shape kind={solid.kind} size={solid.size} upright={solid.upright}>
        <meshStandardMaterial
          color={color}
          emissive={color}
          emissiveIntensity={look === "plain" ? 0.04 : 0.2}
          roughness={0.55}
        />
      </Shape>
    </group>
  );
}

// ---- dragging over a shelf ---------------------------------------------------------------

const plane = new THREE.Plane();
const hit = new THREE.Vector3();

/** Where a ray meets the horizontal plane at z (null: it does not). */
function onLevel(ray, z) {
  plane.set(new THREE.Vector3(0, 0, 1), -z);
  return ray.intersectPlane(plane, hit) ? [hit.x, hit.y] : null;
}

/** Select a part; one that is carried follows the pointer over its shelf. */
function useGrab(ref) {
  const controls = useThree((state) => state.controls);
  const follow = useRef(null);
  const end = (event) => {
    if (!follow.current) return;
    event.stopPropagation();
    if (controls) controls.enabled = true;
    follow.current = null;
    drop();
  };
  return {
    onPointerDown: (event) => {
      if (event.button !== 0) return;
      event.stopPropagation();
      actions.select(ref);
      const part = carried(hangar.get().h.now.recipe, ref);
      const from = part && onLevel(event.ray, event.point.z);
      if (!from) return;
      follow.current = {
        level: event.point.z,
        off: [part.forward - from[0], part.right - from[1]],
        x: event.clientX,
        y: event.clientY,
        moved: false,
      };
      event.target.setPointerCapture(event.pointerId);
      if (controls) controls.enabled = false;
    },
    onPointerMove: (event) => {
      const now = follow.current;
      if (!now) return;
      event.stopPropagation();
      if (!now.moved && Math.hypot(event.clientX - now.x, event.clientY - now.y) < CLICK) return;
      now.moved = true;
      const at = onLevel(event.ray, now.level);
      if (at) moveTo([at[0] + now.off[0], at[1] + now.off[1]], true, event.altKey);
    },
    onPointerUp: end,
    onLostPointerCapture: end,
    onClick: (event) => event.stopPropagation(), // not the floor's
  };
}

function Grabbed({ target, children }) {
  return children(useGrab(target));
}

// ---- round the drone ---------------------------------------------------------------------

function Floor({ z, reach }) {
  const lines = useMemo(() => {
    const points = [];
    for (let k = -10; k <= 10; k++) {
      const at = (k * FLOOR) / 20;
      points.push([at, -FLOOR / 2, 0], [at, FLOOR / 2, 0]);
      points.push([-FLOOR / 2, at, 0], [FLOOR / 2, at, 0]);
    }
    return points;
  }, []);
  return (
    <group position={[0, 0, z]}>
      <mesh rotation={[Math.PI, 0, 0]} position={[0, 0, 0.002]} receiveShadow
        onClick={(event) => event.delta <= CLICK && actions.select(null)}>
        <planeGeometry args={[FLOOR, FLOOR]} />
        <meshStandardMaterial color={COLORS.floor} roughness={1} />
      </mesh>
      <Line points={lines} segments color={COLORS.grid} lineWidth={1} raycast={() => null} />
      {/* The front. */}
      <mesh position={[1.13 * reach, 0, -0.002]} rotation={[0, 0, -Math.PI / 2]}>
        <coneGeometry args={[0.05 * reach, 0.12 * reach, 3]} />
        <meshBasicMaterial color={COLORS.start} />
      </mesh>
    </group>
  );
}

/** The centre of mass, seen through everything, and the middle of the rotors. */
function Centre({ at, ground, reach }) {
  const [x, y, z] = at;
  const r = 0.05 * reach;
  const over = { depthTest: false, transparent: true, raycast: () => null, renderOrder: 8 };
  return (
    <group name="centre">
      <Line points={[[x, y, z], [x, y, ground]]} color={COLORS.plan} lineWidth={1} dashed dashSize={0.012} gapSize={0.008} {...over} />
      <Line points={[[-r, 0, z], [r, 0, z], [0, -r, z], [0, r, z]]} segments color={COLORS.edges} lineWidth={1.5} {...over} />
      <mesh position={at} renderOrder={9} raycast={() => null}>
        <sphereGeometry args={[0.018 * reach, 20, 14]} />
        <meshBasicMaterial color={COLORS.plan} depthTest={false} transparent />
      </mesh>
    </group>
  );
}

/** The whole drone in the part of the window the panels leave free. */
function Camera({ reach, ground, free }) {
  const camera = useThree((state) => state.camera);
  const controls = useThree((state) => state.controls);
  const getState = useThree((state) => state.get);
  const size = useThree((state) => state.size);
  const asked = useStore(hangar, (s) => s.overview);

  useLayoutEffect(() => {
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
    const half = Math.tan((camera.fov * Math.PI) / 360);
    const room = Math.min(width - free.left - free.right, height - free.top - free.bottom);
    const radius = reach * (asked.top ? 1.05 : 0.95);
    controls.target.set(0, 0, asked.top ? 0 : ground / 3);
    const away = new THREE.Vector3(...(asked.top ? [-0.001, 0, -1] : [0.75, 0.62, -0.62]));
    camera.position
      .copy(controls.target)
      .addScaledVector(away.normalize(), (radius * height) / (half * Math.max(room, 100)));
    controls.update();
    // A longer arm does not move the camera; opening a drone, or R, does.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [camera, controls, asked]);

  useEffect(() => {
    // What the keys and the tests need of the camera.
    window.nave = {
      get: hangar.get,
      pixel: (...point) => {
        const p = new THREE.Vector3(...point).project(camera);
        const box = getState().gl.domElement.getBoundingClientRect();
        return [box.left + ((p.x + 1) / 2) * box.width, box.top + ((1 - p.y) / 2) * box.height];
      },
      /** The drone's axis nearest to the screen's right: [forward, right]. */
      right: () => {
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
        return Math.abs(right.x) >= Math.abs(right.y)
          ? [Math.sign(right.x), 0]
          : [0, Math.sign(right.y)];
      },
    };
    return () => delete window.nave;
  }, [camera, getState]);
  return null;
}

/** What a click on a solid selects. */
const TARGETS = { motor: "pair", propeller: "pair", arm: "frame", leg: "frame", board: "frame" };
const targetOf = (ref) => TARGETS[ref] ?? ref;

export default function HangarScene({ free }) {
  const state = useStore(hangar, (s) => s);
  const { selected, verdict, live } = state;
  const { recipe } = drawn(state);
  // The part in hand is where the pointer has it, before Python has answered.
  const placed = (solid) => {
    const part = carried(recipe, solid.ref);
    return live && part ? { ...solid, at: [part.forward, part.right, solid.at[2]] } : solid;
  };
  const look = (target) =>
    verdict.wrong.includes(target) ? "wrong" : selected === target ? "chosen" : "plain";
  return (
    <Canvas
      shadows={{ type: THREE.PCFShadowMap }}
      dpr={[1, 2]}
      camera={{ fov: 30, near: 0.02, far: 100, up: UP, position: [1, 1, -1] }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.NeutralToneMapping;
      }}
      onPointerMissed={(event) => event.type === "click" && actions.select(null)}
    >
      <color attach="background" args={[COLORS.background]} />
      <hemisphereLight args={[0xffffff, 0x2c2c2c, 1.6]} position={UP} />
      <group position={[-FLOOR / 2, -FLOOR / 2, verdict.ground]}>
        <Sun room={[FLOOR, FLOOR, FLOOR / 2]} />
      </group>
      <Floor z={verdict.ground} reach={verdict.reach} />
      {verdict.solids.map((solid) => {
        const target = targetOf(solid.ref);
        return (
          <Grabbed key={solid.name + solid.ref} target={target}>
            {(grab) => <Part solid={placed(solid)} look={look(target)} {...grab} />}
          </Grabbed>
        );
      })}
      <Centre at={verdict.center} ground={verdict.ground} reach={verdict.reach} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.15} minDistance={0.2} maxDistance={8} />
      <Camera reach={verdict.reach} ground={verdict.ground} free={free} />
    </Canvas>
  );
}
