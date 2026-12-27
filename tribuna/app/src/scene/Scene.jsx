// The 3D scene (phase 18): react-three-fiber's <Canvas> holds a three.js
// renderer, scene and camera; what is inside it is three.js objects written as
// components. Drawn in NED, as the simulator computes: the camera's "up" is -z.
// A light from above casts the shadows on the floor: a drone's height shows.
//
// The course is drawn by React (it changes seldom); the recordings (drones,
// paths, trails) by the Engine every frame (engine.js).

import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect } from "react";
import * as THREE from "three";

import { useStore, view } from "../store.js";
import { COLORS } from "../theme.js";
import Course from "./Course.jsx";

export const UP = [0, 0, -1]; // NED: up is -z

/** The sun above the room, its shadow covering the whole floor. */
export function Sun({ room }) {
  const [length, width, height] = room;
  const reach = Math.max(length, width);
  return (
    <directionalLight
      intensity={2.2}
      position={[length * 0.35, width * 0.4, -height * 4]}
      castShadow
      shadow-mapSize={[2048, 2048]}
      shadow-bias={-0.0004}
      shadow-normalBias={0.02}
      shadow-camera-left={-reach}
      shadow-camera-right={reach}
      shadow-camera-top={reach}
      shadow-camera-bottom={-reach}
      shadow-camera-near={0.1}
      shadow-camera-far={height * 8}
    >
      <object3D attach="target" position={[length / 2, width / 2, 0]} />
    </directionalLight>
  );
}

/** The engine's every frame, and the camera: the view in the space the panels
 * leave free, the whole room when the room changes or `r` asks for it. */
function Rig({ engine }) {
  const camera = useThree((state) => state.camera);
  const controls = useThree((state) => state.controls);
  const size = useThree((state) => state.size);
  const getState = useThree((state) => state.get);
  const panels = useStore(view, (v) => v.panels);
  const charts = useStore(view, (v) => v.charts);
  const course = useStore(view, (v) => v.course);
  const overview = useStore(view, (v) => v.overview);
  const room = course ? course.room.join(",") : "";

  // On returning to the screen the course may already be here. Attach the
  // new camera before fitting the room, in the same layout pass.
  useLayoutEffect(() => {
    if (controls) engine.attach(camera, controls);
  }, [engine, camera, controls]);
  useLayoutEffect(() => {
    engine.fit(size.width, size.height);
  }, [engine, camera, controls, size, panels, charts]);
  useLayoutEffect(() => {
    if (!room || !controls) return;
    // The room, or the panels' space, changed, or `r`: the whole room again
    // (not when the window is resized: the view the person chose stays).
    const now = getState().size;
    view.set({ follow: false });
    engine.overview(now.width, now.height);
  }, [engine, getState, room, controls, overview, panels, charts]);

  useFrame((_, delta) => {
    if (engine.filming) return; // a film steps the clock itself (phase 17)
    engine.tick(Math.min(delta, 0.2)); // a stall is not a jump
  });
  return null;
}

/** The film (phase 17, `tribuna.film`): the page at `/?film` draws nothing
 * by itself (the canvas's loop is stopped); `window.tribuna.film(dt, view)`
 * moves the player on by dt [s], puts the camera at the film's `view`
 * (position and target, NED [m]), draws one picture and says whether the
 * recording's drones and course were drawn. As the page before phase 18. */
function Film({ engine }) {
  const advance = useThree((state) => state.advance);
  const controls = useThree((state) => state.controls);
  useEffect(() => {
    engine.filming = true;
    window.tribuna = {
      ...window.tribuna,
      state: engine.feed, // state.player, as the old page's
      showPlan: (on) => view.set({ plan: on }),
      showHitbox: (on) => view.set({ hitbox: on }),
      film: (dt, filmView = null) => {
        engine.filmView = filmView;
        const ready = engine.tick(dt);
        controls?.update();
        advance(performance.now());
        const course = view.get().course;
        return ready && Boolean(course) && engine.drawnCourse === course.id;
      },
    };
  }, [engine, advance, controls]);
  return null;
}

/** What tests read of the scene (window.tribuna.inspect()): plain values. */
function Inspector({ engine }) {
  const camera = useThree((state) => state.camera);
  const scene = useThree((state) => state.scene);
  const controls = useThree((state) => state.controls);
  useEffect(() => {
    const count = (name) => {
      let n = 0;
      scene.traverse((object) => {
        if (object.name === name) n++;
      });
      return n;
    };
    window.tribuna = {
      ...window.tribuna,
      engine,
      inspect: () => {
        const course = view.get().course;
        return {
          course: course?.name ?? null,
          room: course?.room ?? null,
          gates: count("gate"),
          labels: count("label"),
          obstacles: count("obstacle"),
          up: camera.up.toArray(),
          camera: camera.position.toArray(),
          focus: controls?.target.toArray(),
          floor: scene.getObjectByName("floor")?.getWorldPosition(new THREE.Vector3()).toArray(),
          ready: engine.ready,
          drones: engine.drones.map((drone) => ({
            visible: drone.group.visible,
            position: drone.group.position.toArray(),
            quaternion: drone.group.quaternion.toArray(),
            model: drone.model,
            parts: (() => {
              let n = 0; // the meshes that draw it (not its spheres)
              drone.group.traverse((o) => {
                if (o.isMesh && o !== drone.hitbox) n++;
              });
              return n;
            })(),
            rotors: drone.rotors.map((rotor) => rotor.rotation.z),
            hitbox: drone.hitbox.visible,
          })),
          trails: count("trail"),
          plan: engine.plan ? engine.plan.visible : null,
          view: { ...view.get(), course: undefined },
        };
      },
    };
  }, [engine, camera, scene, controls]);
  return null;
}

export default function Scene({ engine, filming = false }) {
  const course = useStore(view, (v) => v.course);
  return (
    <Canvas
      frameloop={filming ? "never" : "always"}
      shadows={{ type: THREE.PCFShadowMap }}
      dpr={[1, 2]}
      camera={{ fov: 32, near: 0.05, far: 1000, up: UP, position: [-8, 12, -10] }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.NeutralToneMapping;
      }}
    >
      <color attach="background" args={[COLORS.background]} />
      <hemisphereLight args={[0xffffff, 0x2c2c2c, 1.5]} position={UP} />
      {course && <Sun room={course.room} />}
      {course && (
        <Course key={course.id} data={course} onDrawn={(id) => (engine.drawnCourse = id)} />
      )}
      <primitive object={engine.root} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.15} />
      <Rig engine={engine} />
      <Inspector engine={engine} />
      {filming && <Film engine={engine} />}
    </Canvas>
  );
}
