// The drone being built, in 3D (phase 22): its parts as they look (../parts, phase
// 22b), the shelf the carried parts are dragged over, and its centre of mass. In the
// drone's axes, x forward, y right and z down, from the middle of its plates; the
// floor is under its legs.

import { Line, OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect, useMemo, useRef } from "react";
import * as THREE from "three";

import { DETAIL, drawn as meshesOf, partsOf } from "../parts/drone.js";
import { Sun, UP } from "../scene/Scene.jsx";
import { useStore } from "../store.js";
import { COLORS } from "../theme.js";
import { actions, drawn, drop, hangar, moveTo } from "./hangar.js";
import { carried } from "./recipe.js";

const CLICK = 5; // [px] a pointer may move and still be a click
const FLOOR = 2; // [m] of floor shown, a line every 10 cm
const HIDDEN = new THREE.MeshBasicMaterial({ visible: false });

// ---- the parts -----------------------------------------------------------------------

/** A plain solid round a part, not drawn: what the pointer finds, quicker than among
 * the part's own triangles. */
function Hit({ box, tube, at = [0, 0, 0] }) {
  return (
    <mesh position={at} rotation={tube ? [Math.PI / 2, 0, 0] : [0, 0, 0]} material={HIDDEN}>
      {box ? <boxGeometry args={box} /> : <cylinderGeometry args={[tube[0], tube[0], tube[1], 20]} />}
    </mesh>
  );
}

/** Everything of the drone that one click selects, placed. `look`: "plain", "chosen"
 * or "wrong". */
function Target({ target, parts, look, ...handlers }) {
  return (
    <group name={target} {...handlers}>
      {parts.map((part, i) => (
        <Part key={i} part={part} look={look} />
      ))}
    </group>
  );
}

function Part({ part, look }) {
  // Kept by size (parts/drone.js): the same meshes while the part is the same.
  const pieces = part.make(DETAIL.close);
  const group = useMemo(() => {
    const made = new THREE.Group();
    made.add(...meshesOf(pieces, look));
    made.traverse((object) => (object.raycast = () => null));
    return made;
  }, [pieces, look]);
  return (
    <group position={part.at}>
      <primitive object={group} />
      {part.hit && <Hit {...part.hit} />}
    </group>
  );
}

/** What there is to point at on the arms and the legs, plain tubes. */
function Frame({ look }) {
  const { frame, rotors } = look;
  const thin = Math.max(...frame.arm, 0.012);
  return (
    <>
      {rotors.map(({ at: [x, y] }, k) => (
        <group key={k} rotation={[0, 0, Math.atan2(y, x)]}>
          <Hit box={[Math.hypot(x, y), thin, thin]} at={[Math.hypot(x, y) / 2, 0, -frame.arm_height]} />
        </group>
      ))}
      {frame.legs &&
        [1, -1].map((side) => (
          <group key={side}>
            <Hit box={[0.03, 0.03, frame.legs.height]} at={[0, side * 0.75 * frame.legs.half_track, frame.legs.height / 2]} />
            <Hit box={[frame.legs.skid, 0.03, 0.03]} at={[0, side * frame.legs.half_track, frame.legs.height - 0.01]} />
          </group>
        ))}
    </>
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

export default function HangarScene({ free }) {
  const state = useStore(hangar, (s) => s);
  const { selected, verdict, live } = state;
  const { ground } = verdict.look;
  const { recipe } = drawn(state);
  const parts = useMemo(() => partsOf(verdict.look), [verdict.look]);
  const targets = [...new Set(parts.map((part) => part.ref))];
  // The part in hand is where the pointer has it, before Python has answered.
  const placed = (part) => {
    const now = live && carried(recipe, part.ref);
    return now ? { ...part, at: [now.forward, now.right, part.at[2]] } : part;
  };
  const markOf = (target) =>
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
      <group position={[-FLOOR / 2, -FLOOR / 2, ground]}>
        <Sun room={[FLOOR, FLOOR, FLOOR / 2]} />
      </group>
      <Floor z={ground} reach={verdict.reach} />
      {targets.map((target) => (
        <Grabbed key={target} target={target}>
          {(grab) => (
            <>
              <Target
                target={target}
                parts={parts.filter((part) => part.ref === target).map(placed)}
                look={markOf(target)}
                {...grab}
              />
              {target === "frame" && (
                <group {...grab}>
                  <Frame look={verdict.look} />
                </group>
              )}
            </>
          )}
        </Grabbed>
      ))}
      <Centre at={verdict.look.center} ground={ground} reach={verdict.reach} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.15} minDistance={0.2} maxDistance={8} />
      <Camera reach={verdict.reach} ground={ground} free={free} />
    </Canvas>
  );
}
