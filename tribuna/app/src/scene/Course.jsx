// A course as the server sends it (/api/course, tribuna.geometry: the shapes
// the collision model uses): floor, walls, edges and grid, the gates numbered
// in the order they are flown, the obstacles, the start. Drawn in NED: x
// North, y East, z down; the floor is z = 0 and the room is above it (z < 0).

import { Line } from "@react-three/drei";
import { useLayoutEffect, useMemo } from "react";
import * as THREE from "three";

import { COLORS, css } from "../theme.js";

/** A BufferGeometry from the server's {positions, index} (flat arrays). */
export function surface(data, smooth = false) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(data.positions, 3));
  geometry.setIndex(data.index);
  if (smooth) geometry.computeVertexNormals();
  return geometry;
}

/** The middle of a geometry's box, and its top (smallest z: up in NED). */
function topMiddle(geometry) {
  geometry.computeBoundingBox();
  const { min, max } = geometry.boundingBox;
  return [(min.x + max.x) / 2, (min.y + max.y) / 2, min.z];
}

/** A round label with a number, drawn on a canvas and shown as a sprite (a
 * picture that always faces the camera), inside the 3D scene: it is drawn
 * with it, so it is in every film's picture too. */
export function NumberLabel({ text, color, position, size = 0.45 }) {
  const texture = useMemo(() => {
    const pixels = 128;
    const paper = document.createElement("canvas");
    paper.width = paper.height = pixels;
    const pen = paper.getContext("2d");
    pen.fillStyle = "rgba(11, 15, 21, 0.8)";
    pen.beginPath();
    pen.arc(pixels / 2, pixels / 2, pixels / 2 - 6, 0, 2 * Math.PI);
    pen.fill();
    pen.lineWidth = 6;
    pen.strokeStyle = color;
    pen.stroke();
    pen.fillStyle = color;
    pen.font = `bold ${pixels * 0.5}px Inter, Segoe UI, sans-serif`;
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    pen.fillText(text, pixels / 2, pixels / 2 + 3);
    const made = new THREE.CanvasTexture(paper);
    made.colorSpace = THREE.SRGBColorSpace;
    return made;
  }, [text, color]);
  return (
    <sprite name="label" position={position} scale={[size, size, 1]}>
      <spriteMaterial map={texture} depthWrite={false} toneMapped={false} />
    </sprite>
  );
}

function Gate({ gate, number }) {
  const geometry = useMemo(() => surface(gate.surface, gate.round), [gate]);
  const [x, y, top] = useMemo(() => topMiddle(geometry), [geometry]);
  return (
    <group name="gate">
      <mesh geometry={geometry} castShadow>
        <meshStandardMaterial
          color={COLORS.gate}
          emissive={COLORS.gate}
          emissiveIntensity={0.18}
          roughness={0.45}
          metalness={0.1}
          flatShading={!gate.round}
        />
      </mesh>
      <NumberLabel text={String(number)} color={css(COLORS.gate)} position={[x, y, top - 0.35]} />
    </group>
  );
}

function Obstacle({ data }) {
  const geometry = useMemo(() => surface(data), [data]);
  return (
    <mesh name="obstacle" geometry={geometry} castShadow receiveShadow>
      <meshStandardMaterial color={COLORS.obstacle} roughness={0.8} flatShading />
    </mesh>
  );
}

/** The walls seen from inside: the far ones show, the near ones (whose outside
 * faces the camera) do not, as in a doll's house; no floor or ceiling face. */
export function Walls({ length, width, height }) {
  const materials = useMemo(() => {
    const wall = new THREE.MeshStandardMaterial({
      color: COLORS.walls,
      side: THREE.BackSide,
      transparent: true,
      opacity: 0.55,
      depthWrite: false,
    });
    const none = new THREE.MeshBasicMaterial({ visible: false });
    return [wall, wall, wall, wall, none, none]; // +x -x +y -y; +z floor, -z ceiling
  }, []);
  return (
    <mesh position={[length / 2, width / 2, -height / 2]} material={materials} receiveShadow>
      <boxGeometry args={[length, width, height]} />
    </mesh>
  );
}

export default function Course({ data, onDrawn }) {
  const [length, width, height] = data.room;
  useLayoutEffect(() => {
    onDrawn?.(data.id); // the course is in the scene now (a film waits for it)
  }, [data, onDrawn]);
  return (
    <group name="course">
      {/* The floor: a plane faces +z; turned half round it faces -z, up. */}
      <mesh
        name="floor"
        rotation={[Math.PI, 0, 0]}
        position={[length / 2, width / 2, 0.004]}
        receiveShadow
      >
        <planeGeometry args={[length, width]} />
        <meshStandardMaterial color={COLORS.floor} roughness={1} />
      </mesh>
      <Walls length={length} width={width} height={height} />
      <Line points={data.grid} segments color={COLORS.grid} lineWidth={1} />
      <Line points={data.edges} segments color={COLORS.edges} lineWidth={1.5} />
      {data.gates.map((gate, k) => (
        <Gate key={k} gate={gate} number={k + 1} />
      ))}
      {data.obstacles.map((obstacle, k) => (
        <Obstacle key={k} data={obstacle} />
      ))}
      <mesh name="start" position={[data.start[0], data.start[1], -0.006]}>
        <ringGeometry args={[0.22, 0.3, 40]} />
        <meshBasicMaterial color={COLORS.start} side={THREE.DoubleSide} />
      </mesh>
    </group>
  );
}
