// What the parts are made of (phase 22b). A material is a few numbers: its colour, how
// much of a metal it is and how rough. Cloth, wound wire and the light a metal
// reflects are pictures worked out here: nothing is loaded, so the page works offline.
//
// A material is asked for by name, with a colour after it when there are several:
// "carbon", "shell:147a5b". `look` is how the hangar marks a part: "plain", "chosen"
// or "wrong".

import * as THREE from "three";

import { COLORS } from "../theme.js";

const TOW = 0.002; // [m] a tow of carbon, 3000 fibres, is about 2 mm wide
export const CLOTH = 4 * TOW; // a 2x2 twill repeats every four tows
const LAYER = 0.0005; // [m] between the lines on a sheet's cut edge
const CHOSEN = 0x5188b1; // the theme's steel

const byte = (v) => Math.round(255 * Math.min(Math.max(v, 0), 1));
const noise = (n) => {
  const s = Math.sin(n * 127.1) * 43758.5453;
  return s - Math.floor(s);
};

function picture(data, side, colour = false) {
  const t = new THREE.DataTexture(data, side, side);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.magFilter = THREE.LinearFilter;
  t.minFilter = THREE.LinearMipmapLinearFilter; // far away, its average: no shimmer
  t.generateMipmaps = true;
  t.anisotropy = 8;
  if (colour) t.colorSpace = THREE.SRGBColorSpace;
  t.needsUpdate = true;
  return t;
}

/** Whether the tow along u passes over, where tow i of v crosses tow j of u. */
export const over = (i, j) => (((i - j) % 4) + 4) % 4 < 2;

/** One repeat of the twill: how it shades, its relief (a normal a pixel) and which way
 * its fibres run, as the light runs along them. */
export function twill(side = 256) {
  const [shade, relief, fibres] = [0, 1, 2].map(() => new Uint8Array(4 * side * side));
  for (let y = 0; y < side; y++)
    for (let x = 0; x < side; x++) {
      const [u, v] = [(4 * (x + 0.5)) / side, (4 * (y + 0.5)) / side];
      const [i, j] = [Math.floor(u), Math.floor(v)];
      const along = over(i, j);
      const across = 2 * ((along ? v : u) % 1) - 1; // -1..1, side to side of the tow
      // -1..1 along the two crossings it passes over.
      const first = along ? (over(i - 1, j) ? i - 1 : i) : over(i, j - 1) ? j : j - 1;
      const run = (along ? u : v) - first - 1;
      const strand = noise(Math.floor((across + 1) * 9) + 31 * (along ? j : i) + (along ? 0 : 977)) - 0.5;
      const bend = [0.2 * run ** 3, 0.3 * across ** 3 + 0.1 * strand];
      const n = new THREE.Vector3(...(along ? bend : [bend[1], bend[0]]), 1).normalize();
      const s = byte(0.9 - 0.3 * Math.abs(across) ** 10 - 0.2 * Math.abs(run) ** 14 + 0.12 * strand);
      const at = 4 * (y * side + x);
      shade.set([s, s, s, 255], at);
      relief.set([byte(n.x / 2 + 0.5), byte(n.y / 2 + 0.5), byte(n.z / 2 + 0.5), 255], at);
      fibres.set([along ? 255 : 128, along ? 128 : 255, 255, 255], at);
    }
  return { shade: picture(shade, side, true), relief: picture(relief, side), fibres: picture(fibres, side) };
}

/** The relief of round ridges side by side: wound wire, or the layers of a sheet. */
function ridges(upright, depth) {
  const n = 32;
  const data = new Uint8Array(4 * n * n);
  for (let y = 0; y < n; y++)
    for (let x = 0; x < n; x++) {
      const tilt = depth * ((2 * ((upright ? y : x) + 0.5)) / n - 1);
      const long = Math.hypot(tilt, 1);
      const [a, b] = upright ? [0, tilt] : [tilt, 0];
      data.set([byte(a / long / 2 + 0.5), byte(b / long / 2 + 0.5), byte(0.5 / long + 0.5), 255], 4 * (y * n + x));
    }
  return picture(data, n);
}

/** What the metals reflect: a dark room with soft lamps above (up is -z). The whole
 * scene is not lit by it, only the parts, so the course looks as it did. */
export function studio(width = 128) {
  const height = width / 2;
  const data = new Uint16Array(4 * width * height);
  const half = THREE.DataUtils.toHalfFloat;
  const lamps = [
    [0.55, 0.5, 0.67, 9, 0.94],
    [-0.75, 0.15, 0.64, 6, 0.93],
    [0.1, -0.85, 0.5, 5, 0.95],
    [-0.3, 0.75, 0.25, 3, 0.96],
  ].map(([x, y, z, power, edge]) => ({ at: new THREE.Vector3(x, y, z).normalize(), power, edge }));
  const way = new THREE.Vector3();
  for (let j = 0; j < height; j++)
    for (let i = 0; i < width; i++) {
      // three.js's equirectangular map: u = atan2(z, x), v = asin(y).
      const a = ((i + 0.5) / width - 0.5) * 2 * Math.PI;
      const b = ((j + 0.5) / height - 0.5) * Math.PI;
      way.set(Math.cos(b) * Math.cos(a), Math.sin(b), -Math.cos(b) * Math.sin(a)); // z up
      let light = 0.12 + 0.4 * Math.max(way.z, 0) + 0.05 * Math.max(-way.z, 0);
      for (const { at, power, edge } of lamps)
        light += power * THREE.MathUtils.smoothstep(way.dot(at), edge - 0.03, edge + 0.02);
      const at = 4 * (j * width + i);
      data.set([half(light), half(light), half(1.04 * light), half(1)], at);
    }
  const t = new THREE.DataTexture(data, width, height, THREE.RGBAFormat, THREE.HalfFloatType);
  t.mapping = THREE.EquirectangularReflectionMapping;
  t.magFilter = t.minFilter = THREE.LinearFilter;
  t.needsUpdate = true;
  return t;
}

/** A battery's label: its cells and capacity. Without a page (tests), none. */
function lettered(text) {
  if (typeof document === "undefined") return null;
  const canvas = document.createElement("canvas");
  [canvas.width, canvas.height] = [512, 160];
  const pen = canvas.getContext("2d");
  pen.fillStyle = "#23272b";
  pen.fillRect(0, 0, 512, 160);
  pen.fillStyle = "#5c7f99";
  pen.fillRect(0, 0, 512, 14);
  pen.fillRect(0, 146, 512, 14);
  pen.fillStyle = "#e6e8ea";
  pen.font = "600 66px Bahnschrift, 'Segoe UI', sans-serif";
  pen.textBaseline = "middle";
  pen.fillText(text, 28, 84, 456);
  const t = new THREE.CanvasTexture(canvas);
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}

// name: [colour, metal, rough]
const PLAIN = {
  carbon: [0x2b2d30, 0.6, 0.52],
  edge: [0x17181a, 0.1, 0.8],
  shell: [0x4a4e52, 0.95, 0.34], // anodised aluminium
  ring: [0x232427, 0.35, 0.42], // the bell's steel, painted
  steel: [0xb4b6b8, 1, 0.3],
  screw: [0x2b2d30, 0.9, 0.45],
  stator: [0x24262a, 0.6, 0.6],
  copper: [0xb9592b, 0.85, 0.36],
  magnet: [0xc6cacd, 1, 0.24],
  nylon: [0x1c1e20, 0, 0.62],
  plastic: [0x2a2d31, 0, 0.45],
  blade: [0x2a2e33, 0, 0.42],
  wire: [0x101113, 0, 0.55],
  foam: [0x141516, 0, 1],
  board: [0x14251c, 0.1, 0.5],
  gilt: [0xb8923f, 0.9, 0.35],
  chip: [0x0d0e0f, 0.2, 0.4],
  fins: [0x8d9297, 0.95, 0.42],
  wrap: [0x1d2124, 0.05, 0.35],
  label: [0x23272b, 0.05, 0.35],
  case: [0x9c9384, 0.1, 0.6],
};

/** What a name is made of: [colour, metal, rough]. */
export function made(name) {
  const [kind, colour] = name.split(":");
  const [plain, metal, rough] = PLAIN[kind];
  return [colour && kind !== "label" ? parseInt(colour, 16) : plain, metal, rough];
}

let shared = null; // the pictures, made once
function pictures() {
  if (!shared) {
    const layers = ridges(true, 0.9);
    layers.repeat.set(1, 1 / LAYER);
    shared = { cloth: twill(), wire: ridges(false, 1.6), layers, room: studio() };
  }
  return shared;
}

function create(name) {
  const { cloth, wire, layers, room } = pictures();
  const [color, metalness, roughness] = made(name);
  const kind = name.split(":")[0];
  const common = { color, metalness, roughness, envMap: room, envMapIntensity: 0.75 };
  if (kind === "carbon")
    return new THREE.MeshPhysicalMaterial({
      ...common,
      map: cloth.shade,
      normalMap: cloth.relief,
      anisotropy: 0.8,
      anisotropyMap: cloth.fibres,
      clearcoat: 0.35, // the resin over the cloth
      clearcoatRoughness: 0.3,
    });
  if (kind === "copper") common.normalMap = wire;
  if (kind === "edge") common.normalMap = layers;
  if (kind === "label") {
    const map = lettered(name.slice(6));
    if (map) Object.assign(common, { map, color: 0xffffff });
  }
  return new THREE.MeshStandardMaterial(common);
}

const kept = new Map();

/** The material of a name, marked or not; the same one each time. */
export function material(name, look = "plain") {
  const key = `${name}|${look}`;
  if (!kept.has(key)) {
    const m = create(name);
    if (look !== "plain") {
      const mark = look === "wrong" ? COLORS.crashed : CHOSEN;
      // Its colour goes most of the way to the mark's; its cloth or its shine stay.
      m.color.lerp(new THREE.Color(mark), 0.75);
      m.emissive = new THREE.Color(mark);
      m.emissiveIntensity = 0.3;
    }
    kept.set(key, m);
  }
  return kept.get(key);
}

let painted = null;
/** For many drones: one material for all, the colours in the mesh's points. */
export function paint() {
  painted ??= new THREE.MeshStandardMaterial({
    vertexColors: true,
    metalness: 0.35,
    roughness: 0.5,
    envMap: pictures().room,
    envMapIntensity: 0.75,
  });
  return painted;
}
