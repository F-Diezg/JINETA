"""Make the viewer's 3D drone models from PX4's Gazebo models (phase 18).

    python -m tools.drone_models --x500 <PX4-gazebo-models>
    python -m tools.drone_models --iris-body <rotors_simulator>
                                 --iris-propellers <PX4-gazebo-models>

Each argument is a clone of the repository (at the commits in SOURCES). A drone
not asked for keeps its model. It writes tribuna/models/: one .glb
per drone and models.json, the catalogue the viewer reads (each model's
source, licence, the rotors it was made for, its size). Needs trimesh,
pycollada and fast-simplification (`pip install trimesh pycollada
fast-simplification`): only this script uses them, so they are not in
requirements.txt; the models it makes live in the repository.

The Iris (phase 23): its body is RotorS's own mesh, of which PX4's `iris.stl` was a
lighter copy, and its propellers are those PX4-gazebo-models keeps, the same files.
Both repositories say their licence (LICENSE-iris.txt); PX4's, where the model came
from until then, has none. Its meshes are placed with the drone file's own rotors
(`Meshes`): no SDF is read.

How a model is made:
- Every visual of the Gazebo model (SDF) is placed where the SDF says: its
  link's pose, then its own pose and scale (SDF poses are x y z roll pitch
  yaw, the rotation Rz(yaw) Ry(pitch) Rx(roll), positions FLU [m]).
- Its axes are turned to Jineta's body axes, FRD from the drone's centre of
  mass (`center_of_mass` in its drone file): p_frd = diag(1, -1, -1) (p_flu
  - com). That is a half turn about x (no mirror), so the faces keep their
  sides. The .glb is in FRD metres, not glTF's usual y-up: the viewer puts
  it under the drone's body, which is FRD.
- The body's visuals become one node, `frame`; each rotor link becomes a node
  `rotor_<k>` (k as the SDF's motor number, PX4's order, as in the drone file)
  placed at the rotor's hub, holding that rotor's propeller and motor bell in
  its own axes: turning the node about its z axis spins the propeller.
- Every mesh is simplified (fast-simplification, quadric decimation) to a
  budget of triangles: the X500's frame alone is 179 000, and 64 drones are
  drawn at once; where that stalls (open meshes in pieces), by vertex
  clustering in cells of at most 4 mm. Colours are plain (no textures): the
  meshes' own material colours where they have one, else the SDF's Gazebo
  material (its colours from Gazebo's media/materials/scripts/gazebo.material).
"""

import argparse
import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
import yaml
from trimesh.visual.material import PBRMaterial

from jineta.picadero.drone import load_drone
from jineta.picadero.recording import drone_shape

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "tribuna" / "models"
FLU_TO_FRD = np.diag([1.0, -1.0, -1.0])

# Gazebo classic's colours by name (gazebosim/gazebo-classic at b22c6e1,
# media/materials/scripts/gazebo.material: their diffuse colour).
GAZEBO_COLOURS = {
    "Gazebo/DarkGrey": (0.175, 0.175, 0.175),
    "Gazebo/Blue": (0.0, 0.0, 1.0),
}
PROPELLER = (0.08, 0.08, 0.09)  # meshes with no colour of their own (STL)
CARBON = (0.11, 0.11, 0.12)  # the X500's carbon fibre (a texture there: white)


@dataclass(frozen=True)
class Source:
    """One drone's model: where it comes from and how it is made."""

    name: str  # the drone file's name, and the model's file name
    drone_file: str  # its drone file in drones/ (its centre of mass)
    repository: str
    commit: str
    model: str  # the model's folder in the repository
    sdf: str  # its SDF file in that folder
    licence: str
    budget: dict[str, int] = field(default_factory=dict)  # triangles per mesh file
    skip: tuple[str, ...] = ()  # visuals left out (by name)
    colours: dict[str, tuple[float, float, float]] = field(default_factory=dict)


SOURCES = (
    Source(
        name="x500",
        drone_file="drones/x500.yaml",
        repository="https://github.com/PX4/PX4-gazebo-models",
        commit="e5997f4",
        model="models/x500_base",
        sdf="model.sdf",
        licence=(
            "BSD 3-Clause, Copyright (c) 2022, Rudis Laboratories "
            "(models/x500_base/LICENSE)"
        ),
        budget={
            "NXP-HGD-CF.dae": 14_000,
            "5010Base.dae": 400,
            "5010Bell.dae": 500,
            "1345_prop_ccw.stl": 1_400,
            "1345_prop_cw.stl": 1_400,
        },
        # Three flat labels on the flight controller (textured planes).
        skip=("NXP_FMUK66_FRONT", "NXP_FMUK66_TOP", "RDDRONE_FMUK66_TOP"),
        colours={"CarbonFiber": CARBON},
    ),
)


@dataclass(frozen=True)
class Meshes:
    """A drone's model from mesh files alone, each in its own link's axes (FLU, its
    origin the link's): the body, and a propeller on each of the drone file's rotors."""

    name: str
    drone_file: str
    source: str
    licence: str
    body: tuple[str, int]  # its file in the first clone, and its triangles
    propellers: dict[int, str]  # by spin, their files in the second
    propeller_triangles: int
    colours: tuple[tuple[float, float, float], ...]  # the body's, each rotor's


BLUE, GREY = GAZEBO_COLOURS["Gazebo/Blue"], GAZEBO_COLOURS["Gazebo/DarkGrey"]
IRIS = Meshes(
    name="iris",
    drone_file="drones/iris.yaml",
    source=(
        "body: https://github.com/ethz-asl/rotors_simulator at cd813b7, "
        "rotors_description/meshes/iris.dae; propellers: "
        "https://github.com/PX4/PX4-gazebo-models at 46f42e7, "
        "models/px4vision/meshes/iris_prop_ccw.dae and _cw.dae"
    ),
    licence=(
        "body: Apache 2.0 (rotors_description/package.xml: ASL 2.0), by Thomas "
        "Gubler; propellers: BSD 3-Clause, Copyright (c) 2022, PX4 Autopilot for "
        "Drones (LICENSE); simplified and coloured here (LICENSE-iris.txt)"
    ),
    body=("rotors_description/meshes/iris.dae", 24_000),
    propellers={
        1: "models/px4vision/meshes/iris_prop_ccw.dae",
        -1: "models/px4vision/meshes/iris_prop_cw.dae",
    },
    propeller_triangles=900,
    # The two in front blue, as PX4's Iris.
    colours=(GREY, BLUE, GREY, BLUE, GREY),
)


def pose_matrix(text: str | None) -> np.ndarray:
    """An SDF pose "x y z roll pitch yaw" as a 4x4 transform (rotation
    Rz(yaw) Ry(pitch) Rx(roll), then the translation)."""
    values = [float(v) for v in (text or "0 0 0 0 0 0").split()]
    x, y, z, roll, pitch, yaw = values
    matrix = trimesh.transformations.euler_matrix(roll, pitch, yaw, "sxyz")
    matrix[:3, 3] = (x, y, z)
    return matrix


def clustered(mesh: trimesh.Trimesh, cell: float) -> trimesh.Trimesh:
    """Vertex clustering: the vertices in each cube of side `cell` [m] become
    their mean; faces that lose a corner that way are dropped. Coarse, but it
    never stalls: quadric decimation keeps a mesh's open edges, and on some of
    these meshes (the X500's propellers, open and in pieces) it stops far
    above its target."""
    keys = np.floor(mesh.vertices / cell).astype(np.int64)
    cells, which = np.unique(keys, axis=0, return_inverse=True)
    which = which.ravel()
    sums = np.zeros((len(cells), 3))
    np.add.at(sums, which, mesh.vertices)
    points = sums / np.bincount(which)[:, None]
    faces = which[mesh.faces]
    kept = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
    kept &= faces[:, 0] != faces[:, 2]
    out = trimesh.Trimesh(points, faces[kept], process=True)
    out.update_faces(out.unique_faces())
    return out


def simplified(mesh: trimesh.Trimesh, triangles: int) -> trimesh.Trimesh:
    """The mesh decimated to about `triangles` triangles (never more than it
    had): quadric decimation first (it keeps the shape best), then vertex
    clustering in cells growing from 0.5 to 4 mm where that stalled; its
    normals split where faces meet at more than 35 degrees."""
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, process=True)
    if len(mesh.faces) > triangles:
        points, faces = fast_simplification.simplify(
            mesh.vertices.astype(np.float32),
            mesh.faces.astype(np.int32),
            target_reduction=1.0 - triangles / len(mesh.faces),
        )
        mesh = trimesh.Trimesh(points, faces, process=True)
    cell = 0.0005
    while len(mesh.faces) > 1.15 * triangles and cell <= 0.004:
        mesh = clustered(mesh, cell)
        cell *= 1.5
    return trimesh.graph.smooth_shade(mesh, angle=np.radians(35.0))


def parts(path: Path, budget: int) -> list[tuple[str, trimesh.Trimesh, tuple]]:
    """The meshes of a mesh file, each with its material's name and colour,
    placed as the file places them; the file's budget of triangles shared in
    proportion to their size."""
    scene = trimesh.load(path, force="scene")
    pieces = []
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        mesh = scene.geometry[name].copy()
        mesh.apply_transform(transform)
        material = getattr(mesh.visual, "material", None)
        colour = None
        if material is not None and getattr(material, "main_color", None) is not None:
            colour = tuple(float(c) / 255.0 for c in material.main_color[:3])
        pieces.append((name.removesuffix("-mesh"), mesh, colour))
    total = sum(len(m.faces) for _, m, _ in pieces)
    return [
        (
            name,
            simplified(mesh, max(60, round(budget * len(mesh.faces) / total))),
            colour,
        )
        for name, mesh, colour in pieces
    ]


def gazebo_colour(visual: ET.Element) -> tuple[float, float, float] | None:
    """A visual's colour by its Gazebo material script's name, if it has one."""
    name = visual.findtext("material/script/name")
    return GAZEBO_COLOURS.get(name.strip()) if name else None


def centre_of_mass_flu(drone_file: Path) -> np.ndarray:
    """The drone file's centre of mass from its origin, FLU (its `frame` says
    how the file writes it)."""
    data = yaml.safe_load(drone_file.read_text(encoding="utf-8"))
    com = np.array(data.get("center_of_mass", [0.0, 0.0, 0.0]), dtype=float)
    return com if data["frame"] == "flu" else FLU_TO_FRD @ com


def material(name: str, colour: tuple[float, float, float]) -> PBRMaterial:
    return PBRMaterial(
        name=name,
        baseColorFactor=[*colour, 1.0],
        metallicFactor=0.1,
        roughnessFactor=0.6,
    )


def build(source: Source, clone: Path) -> tuple[trimesh.Scene, dict]:
    """The model of one drone, and its entry in the catalogue."""
    folder = clone / source.model
    drone = load_drone(ROOT / source.drone_file)
    com_flu = centre_of_mass_flu(ROOT / source.drone_file)
    sdf = ET.parse(folder / source.sdf).getroot()
    scene = trimesh.Scene()
    scene.graph.update(frame_to="frame", frame_from=scene.graph.base_frame)
    rotors = []
    spins: dict[int, int] = {}
    reach = 0.0  # the propellers' tips from their axes [m]
    counted = 0
    for link in sdf.iter("link"):
        name = link.get("name")
        link_pose = pose_matrix(link.findtext("pose"))
        is_rotor = name.startswith("rotor_")
        if is_rotor:
            number = int(name.removeprefix("rotor_"))
            hub = FLU_TO_FRD @ (link_pose[:3, 3] - com_flu)
            node = f"rotor_{number}"
            placed = np.eye(4)
            placed[:3, 3] = hub
            scene.graph.update(
                frame_to=node, frame_from=scene.graph.base_frame, matrix=placed
            )
            rotors.append((number, hub))
        for visual in link.findall("visual"):
            uri = visual.findtext("geometry/mesh/uri")
            if visual.get("name") in source.skip or uri is None:
                continue
            file = uri.strip().split("/")[-1]
            scale = np.eye(4)
            scale[:3, :3] *= np.diag(
                [
                    float(s)
                    for s in (visual.findtext("geometry/mesh/scale") or "1 1 1").split()
                ]
            )
            # In the rotor's own axes (its hub at the origin) or the body's.
            place = pose_matrix(visual.findtext("pose")) @ scale
            if not is_rotor:
                place = link_pose @ place
            turn = np.eye(4)
            turn[:3, :3] = FLU_TO_FRD
            if not is_rotor:
                shift = np.eye(4)
                shift[:3, 3] = -com_flu
                turn = turn @ shift
            propeller = is_rotor and "prop" in file
            if propeller:  # its mesh file says which way it turns
                spins[number] = 1 if "ccw" in file else -1
            fallback = gazebo_colour(visual)
            for k, (part, mesh, colour) in enumerate(
                parts(folder / "meshes" / file, source.budget[file])
            ):
                mesh.apply_transform(turn @ place)
                if propeller:
                    reach = max(reach, float(np.max(np.hypot(*mesh.vertices[:, :2].T))))
                chosen = source.colours.get(part) or colour or fallback or PROPELLER
                mesh.visual = trimesh.visual.TextureVisuals(
                    material=material(part, chosen)
                )
                scene.add_geometry(
                    mesh,
                    geom_name=f"{visual.get('name')}_{k}",
                    parent_node_name=f"rotor_{number}" if is_rotor else "frame",
                )
                counted += len(mesh.faces)
    rotors.sort()
    entry = {
        "file": f"{source.name}.glb",
        "drone": drone.name,
        "source": (
            f"{source.repository} at {source.commit}, {source.model}/{source.sdf}"
        ),
        "licence": source.licence,
        "rotors": [[round(float(v), 6) for v in hub] for _, hub in rotors],
        "spins": [spins[k] for k, _ in rotors],
        "propeller_radius": round(reach, 4),
        "triangles": counted,
    }
    shape = drone_shape(drone.profile)
    gap = np.max(np.abs(np.array(entry["rotors"]) - shape.rotors))
    if gap > 1e-3:
        raise SystemExit(f"{source.name}: rotors {gap:.4f} m from the drone file's")
    if entry["spins"] != shape.spins.tolist():
        raise SystemExit(f"{source.name}: spins {entry['spins']}, not the drone file's")
    return scene, entry


def placed(source: Meshes, clones: tuple[Path, Path]) -> tuple[trimesh.Scene, dict]:
    """The model of a drone from its meshes, and its entry in the catalogue."""
    drone = load_drone(ROOT / source.drone_file)
    com_flu = centre_of_mass_flu(ROOT / source.drone_file)
    turn = np.eye(4)
    turn[:3, :3] = FLU_TO_FRD
    scene = trimesh.Scene()
    scene.graph.update(frame_to="frame", frame_from=scene.graph.base_frame)
    counted, reach = 0, 0.0

    def add(path: Path, triangles: int, colour, node: str, shift) -> None:
        nonlocal counted, reach
        for k, (part, mesh, _) in enumerate(parts(path, triangles)):
            mesh.apply_transform(turn)
            mesh.apply_translation(shift)
            if node != "frame":
                reach = max(reach, float(np.max(np.hypot(*mesh.vertices[:, :2].T))))
            mesh.visual = trimesh.visual.TextureVisuals(material=material(part, colour))
            scene.add_geometry(mesh, geom_name=f"{node}_{k}", parent_node_name=node)
            counted += len(mesh.faces)

    file, triangles = source.body
    add(clones[0] / file, triangles, source.colours[0], "frame", -FLU_TO_FRD @ com_flu)
    rotors = drone.profile.params.rotors
    for i, rotor in enumerate(rotors):
        at = np.eye(4)
        at[:3, 3] = rotor.position
        node = f"rotor_{i}"
        scene.graph.update(frame_to=node, frame_from=scene.graph.base_frame, matrix=at)
        add(
            clones[1] / source.propellers[rotor.spin],
            source.propeller_triangles,
            source.colours[i + 1],
            node,
            np.zeros(3),
        )
    entry = {
        "file": f"{source.name}.glb",
        "drone": drone.name,
        "source": source.source,
        "licence": source.licence,
        "rotors": [[round(float(v), 6) for v in r.position] for r in rotors],
        "spins": [int(r.spin) for r in rotors],
        "propeller_radius": round(reach, 4),
        "triangles": counted,
    }
    return scene, entry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--x500", type=Path, help="PX4-gazebo-models")
    parser.add_argument("--iris-body", type=Path, help="rotors_simulator")
    parser.add_argument("--iris-propellers", type=Path, help="PX4-gazebo-models")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    if (args.iris_body is None) != (args.iris_propellers is None):
        parser.error("--iris-body and --iris-propellers go together")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "models.json"
    known = path.read_text(encoding="utf-8") if path.is_file() else '{"models": {}}'
    catalogue = json.loads(known)["models"]
    made = {}
    if args.x500:
        (x500,) = SOURCES
        made["x500"] = build(x500, args.x500)
    if args.iris_body:
        made["iris"] = placed(IRIS, (args.iris_body, args.iris_propellers))
    for name, (scene, entry) in made.items():
        (args.out / entry["file"]).write_bytes(scene.export(file_type="glb"))
        catalogue[name] = entry
        size = (args.out / entry["file"]).stat().st_size
        print(f"{entry['file']}: {entry['triangles']} triangles, {size / 1e6:.2f} MB")
    note = "written by `python -m tools.drone_models`; see its docstring"
    text = json.dumps({"note": note, "models": catalogue}, indent=1)
    path.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
