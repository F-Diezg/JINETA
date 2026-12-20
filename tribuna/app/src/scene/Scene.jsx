// The 3D scene (phase 18): react-three-fiber's <Canvas> holds a three.js
// renderer, scene and camera; what is inside it is three.js objects written as
// components. Drawn in NED, as the simulator computes: the camera's "up" is -z.
// A light from above casts the shadows on the floor: a drone's height shows.

import { OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { useEffect, useLayoutEffect } from "react";
import * as THREE from "three";

import { COLORS } from "../theme.js";
import Course from "./Course.jsx";

export const UP = [0, 0, -1]; // NED: up is -z

/** The camera where the server says the whole room is seen (its overview). */
function Overview({ course }) {
  const camera = useThree((state) => state.camera);
  const controls = useThree((state) => state.controls);
  useLayoutEffect(() => {
    if (!controls) return;
    camera.position.fromArray(course.camera.position);
    controls.target.fromArray(course.camera.focus);
    controls.update();
  }, [course, camera, controls]);
  return null;
}

/** The sun above the room, its shadow covering the whole floor. */
function Sun({ room }) {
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

/** What tests read of the scene (window.tribuna.inspect()): plain numbers. */
function Inspector({ course }) {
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
      inspect: () => ({
        course: course.name,
        room: course.room,
        gates: count("gate"),
        labels: count("label"),
        obstacles: count("obstacle"),
        up: camera.up.toArray(),
        camera: camera.position.toArray(),
        focus: controls?.target.toArray(),
        floor: scene.getObjectByName("floor")?.getWorldPosition(new THREE.Vector3()).toArray(),
      }),
    };
  }, [course, camera, scene, controls]);
  return null;
}

export default function Scene({ course }) {
  return (
    <Canvas
      shadows={{ type: THREE.PCFShadowMap }}
      dpr={[1, 2]}
      camera={{ fov: 32, near: 0.05, far: 1000, up: UP, position: course.camera.position }}
      onCreated={({ gl }) => {
        gl.toneMapping = THREE.NeutralToneMapping;
      }}
    >
      <color attach="background" args={[COLORS.background]} />
      <hemisphereLight args={[0xc9d8ff, 0x1a1e26, 1.4]} position={UP} />
      <Sun room={course.room} />
      <Course data={course} />
      <OrbitControls makeDefault enableDamping dampingFactor={0.15} />
      <Overview course={course} />
      <Inspector course={course} />
    </Canvas>
  );
}
