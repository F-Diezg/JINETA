"""The 3D models of drones the viewer draws (phase 18).

`tribuna/models/` holds one .glb per drone made from PX4's Gazebo models by
`tools/drone_models.py`, and models.json, their catalogue: each model's
source and licence, and the rotors it was made for (body axes FRD from the
centre of mass [m], PX4's motor order), their spins and its propellers'
radius as drawn.

A recording keeps its drone's shape (`DroneShape`), not its name, so a model
is chosen by shape: the one whose rotors are within `MATCH` of the drone's,
with the same spins. Recordings made before phase 18 find their model the
same way; a drone with no model (any other drone file) is drawn from its
shape as before.

A drone built in the hangar (phase 22b) is drawn from its parts instead, by code
(`look_for`, tribuna/app/src/parts/): its recording keeps which they are.

A .glb (binary glTF) is a 12-byte header, a JSON chunk (the scene: nodes,
meshes, materials, and accessors that say where each array is) and a binary
chunk (the arrays). `read_glb` reads both and `node_vertices` a node's
vertex positions, with NumPy only: the tests check the models with it.
"""

import json
import struct
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from jineta.core.strict import FileError
from jineta.guarnes.build import Recipe, assemble
from jineta.guarnes.look import look_of
from jineta.picadero.recording import DroneShape

MODELS = Path(__file__).resolve().parent / "models"
MATCH = 1e-3  # [m] a model's rotors and a drone's: the same within a millimetre

GLB_MAGIC = 0x46546C67  # "glTF"
JSON_CHUNK, BIN_CHUNK = 0x4E4F534A, 0x004E4942  # "JSON", "BIN\0"
COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
FLOAT = 5126  # glTF's code for 32-bit floats


@dataclass(frozen=True)
class Model:
    """One drone's model, as models.json describes it."""

    name: str
    file: str
    drone: str
    source: str
    licence: str
    rotors: np.ndarray
    spins: np.ndarray
    propeller_radius: float
    triangles: int

    def fits(self, shape: DroneShape) -> bool:
        """Whether this model draws a drone of this shape."""
        return (
            self.rotors.shape == shape.rotors.shape
            and bool(np.all(np.abs(self.rotors - shape.rotors) <= MATCH))
            and bool(np.array_equal(self.spins, shape.spins))
        )


def catalogue(folder: Path = MODELS) -> list[Model]:
    """The models in `folder` (none when it has no models.json)."""
    path = folder / "models.json"
    if not path.is_file():
        return []
    entries = json.loads(path.read_text(encoding="utf-8"))["models"]
    return [
        Model(
            name=name,
            file=entry["file"],
            drone=entry["drone"],
            source=entry["source"],
            licence=entry["licence"],
            rotors=np.array(entry["rotors"], dtype=float),
            spins=np.array(entry["spins"], dtype=int),
            propeller_radius=float(entry["propeller_radius"]),
            triangles=int(entry["triangles"]),
        )
        for name, entry in entries.items()
    ]


def model_for(shape: DroneShape, models: list[Model] | None = None) -> Model | None:
    """The model that draws a drone of this shape, or None."""
    for model in catalogue() if models is None else models:
        if model.fits(shape):
            return model
    return None


@lru_cache(maxsize=16)
def _built(recipe: Recipe) -> tuple[dict[str, Any], np.ndarray, np.ndarray, float]:
    made = assemble(recipe)
    rotors = made.params.rotors
    return (
        look_of(made),
        np.array([rotor.position for rotor in rotors]),
        np.array([rotor.spin for rotor in rotors]),
        float(made.params.propeller_radius),
    )


def look_for(shape: DroneShape) -> dict[str, Any] | None:
    """What the parts of a drone look like (`guarnes.look`), or None: it was not built
    from parts, one of them is no longer in the catalogue, or the numbers it flies
    were changed by hand and are no longer those of its parts."""
    if shape.build is None:
        return None
    try:
        look, rotors, spins, radius = _built(shape.build)
    except FileError:
        return None
    same = (
        rotors.shape == shape.rotors.shape
        and bool(np.all(np.abs(rotors - shape.rotors) <= MATCH))
        and bool(np.array_equal(spins, shape.spins))
        and abs(radius - shape.propeller_radius) <= MATCH
    )
    return look if same else None


def read_glb(path: Path) -> tuple[dict[str, Any], bytes]:
    """A .glb's scene (its JSON) and its binary chunk."""
    data = Path(path).read_bytes()
    magic, version, length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2 or length != len(data):
        raise ValueError(f"{path}: not a glTF 2 binary file")
    size, kind = struct.unpack_from("<II", data, 12)
    if kind != JSON_CHUNK:
        raise ValueError(f"{path}: no JSON chunk first")
    scene = json.loads(data[20 : 20 + size])
    start = 20 + size
    binary = b""
    if start < len(data):
        size, kind = struct.unpack_from("<II", data, start)
        if kind == BIN_CHUNK:
            binary = data[start + 8 : start + 8 + size]
    return scene, binary


def accessor(scene: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    """An accessor's array of 32-bit floats (positions), one row per element."""
    a = scene["accessors"][index]
    if a["componentType"] != FLOAT:
        raise ValueError("only float accessors are read here")
    view = scene["bufferViews"][a["bufferView"]]
    width = COMPONENTS[a["type"]]
    stride = view.get("byteStride", 4 * width)
    if stride != 4 * width:
        raise ValueError("interleaved arrays are not read here")
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    flat = np.frombuffer(binary, np.float32, a["count"] * width, start)
    return flat.reshape(a["count"], width).astype(float)


def node_index(scene: dict[str, Any], name: str) -> int:
    for k, node in enumerate(scene["nodes"]):
        if node.get("name") == name:
            return k
    raise KeyError(name)


def _translation(node: dict[str, Any]) -> np.ndarray:
    """A node's place in its parent's axes [m]: the models are made with
    translations only (trimesh writes them as a 4x4 matrix, column by column),
    so a node turned or scaled is refused, not read."""
    if "matrix" in node:
        matrix = np.array(node["matrix"], dtype=float).reshape(4, 4).T
        turned = not np.allclose(matrix[:3, :3], np.eye(3), atol=1e-12)
        if turned or "rotation" in node or "scale" in node:
            raise ValueError(f"node {node.get('name')!r} is turned or scaled")
        return matrix[:3, 3]
    if "rotation" in node or "scale" in node:
        raise ValueError(f"node {node.get('name')!r} is turned or scaled")
    return np.array(node.get("translation", [0.0, 0.0, 0.0]), dtype=float)


def node_vertices(scene: dict[str, Any], binary: bytes, name: str) -> np.ndarray:
    """The vertex positions of every mesh below the node `name`, in that
    node's own axes (its children's translations added; the node's own not)."""
    found: list[np.ndarray] = []

    def walk(index: int, offset: np.ndarray) -> None:
        node = scene["nodes"][index]
        if "mesh" in node:
            for primitive in scene["meshes"][node["mesh"]]["primitives"]:
                points = accessor(scene, binary, primitive["attributes"]["POSITION"])
                found.append(points + offset)
        for child in node.get("children", []):
            walk(child, offset + _translation(scene["nodes"][child]))

    walk(node_index(scene, name), np.zeros(3))
    return np.concatenate(found) if found else np.zeros((0, 3))


def node_translation(scene: dict[str, Any], name: str) -> np.ndarray:
    """Where a node is placed in its parent's axes [m]."""
    return _translation(scene["nodes"][node_index(scene, name)])
