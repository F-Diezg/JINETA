"""Tests for the drones' 3D models (phase 18, `tribuna.models`,
tribuna/models/ made by tools/drone_models.py): each model is the drone
Jineta flies, read from the .glb itself with NumPy: its rotors where the
drone file puts them (FRD from the centre of mass, PX4's motor order), its
propellers centred on their axes with the radius the catalogue says, its
landing gear where the file's contact points are, light enough for 64
drones at once; and the server hands each drone its model."""

import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.picadero.drone import load_drone
from jineta.picadero.recording import DroneShape, drone_shape
from tribuna.models import (
    MATCH,
    MODELS,
    catalogue,
    model_for,
    node_index,
    node_translation,
    node_vertices,
    read_glb,
)
from tribuna.preview import preview
from tribuna.server import drone_json, start

ROOT = Path(__file__).resolve().parents[1]
DRONES = {"x500": "drones/x500.yaml", "iris": "drones/iris.yaml"}
# How far below the drone file's contact points the model's lowest point is
# [m]: the X500's foam pads, 2 mm; the Iris's legs reach 11 mm below the
# bottom of its Gazebo collision box (loose end 89).
FEET = {"x500": 0.002, "iris": 0.011}
TRIANGLES = 30_000  # per drone: 64 of them are drawn at once


def shape_of(name: str) -> DroneShape:
    return drone_shape(load_drone(ROOT / DRONES[name]).profile)


@pytest.fixture(scope="module")
def models():
    return {model.name: model for model in catalogue()}


def test_the_catalogue_says_where_each_model_comes_from(models):
    assert sorted(models) == ["iris", "x500"]
    assert models["x500"].drone == "X500" and models["iris"].drone == "Iris"
    assert "PX4-gazebo-models at e5997f4" in models["x500"].source
    assert "rotors_simulator at cd813b7" in models["iris"].source
    assert "PX4-gazebo-models at 46f42e7" in models["iris"].source
    assert "BSD 3-Clause" in models["x500"].licence
    assert "Apache 2.0" in models["iris"].licence
    assert "BSD 3-Clause" in models["iris"].licence
    terms = (MODELS / "LICENSE-iris.txt").read_text(encoding="utf-8")
    assert "Version 2.0, January 2004" in terms and "PX4 Autopilot for Drones" in terms
    assert "END OF TERMS AND CONDITIONS" in terms and "simplified" in terms
    licence = (MODELS / "LICENSE-x500.txt").read_text(encoding="utf-8")
    assert "Rudis Laboratories" in licence and "BSD 3-Clause" in licence
    for model in models.values():
        assert (MODELS / model.file).is_file()


@pytest.mark.parametrize("name", ["x500", "iris"])
def test_a_model_s_rotors_are_its_drone_file_s(models, name):
    """The rotors' nodes: four, in PX4's motor order, at the drone file's
    rotors (body axes FRD from the centre of mass) within a millimetre, and
    the catalogue says the same; spins as the file's."""
    model = models[name]
    shape = shape_of(name)
    scene, _ = read_glb(MODELS / model.file)
    hubs = np.array([node_translation(scene, f"rotor_{k}") for k in range(4)])
    assert np.max(np.abs(hubs - shape.rotors)) <= MATCH
    assert np.allclose(hubs, model.rotors, atol=1e-6)
    assert np.array_equal(model.spins, shape.spins)
    assert [n.get("name") for n in scene["nodes"]].count("frame") == 1
    with pytest.raises(KeyError):
        node_translation(scene, "rotor_4")


@pytest.mark.parametrize("name", ["x500", "iris"])
def test_a_propeller_turns_about_its_hub(models, name):
    """A rotor node's propeller (and motor) in the node's own axes: centred
    on its z axis (the middle of their box within 5 mm of it: the Iris's
    counter-clockwise propeller is 4.3 mm off in its own mesh), flat across
    that axis, the longest reach the catalogue's radius (the Iris's two
    propellers differ: 0.1295 m and 0.1331 m), within 1 cm of the drone
    file's (the X500's drawn propeller is 0.147 m, its file's 0.140 m: the
    collision box's; the Iris's 0.133 m and 0.128 m)."""
    model = models[name]
    scene, binary = read_glb(MODELS / model.file)
    reaches = []
    for k in range(4):
        points = node_vertices(scene, binary, f"rotor_{k}")
        radial = np.hypot(points[:, 0], points[:, 1])
        reaches.append(np.max(radial))
        middle = (np.max(points[:, :2], 0) + np.min(points[:, :2], 0)) / 2
        assert np.all(np.abs(middle) < 0.005)  # the Iris's ccw blades: 4.3 mm
        assert np.ptp(points[:, 2]) < 0.05  # flat, across the axis
    assert max(reaches) == pytest.approx(model.propeller_radius, abs=2e-4)
    assert min(reaches) > model.propeller_radius - 0.005
    radius = load_drone(ROOT / DRONES[name]).profile.params.propeller_radius
    assert 0 < model.propeller_radius - radius < 0.01


@pytest.mark.parametrize("name", ["x500", "iris"])
def test_a_model_stands_on_its_drone_file_s_landing_gear(models, name):
    """FRD: the frame's lowest point (largest z: z is down) is at the drone
    file's contact points, the rotors above the centre of mass (z < 0), the
    body about as wide as the file's rotors reach."""
    model = models[name]
    scene, binary = read_glb(MODELS / model.file)
    frame = node_vertices(scene, binary, "frame")
    gear = load_drone(ROOT / DRONES[name]).profile.gear.points
    below = np.max(frame[:, 2]) - np.max(gear[:, 2])
    assert below == pytest.approx(FEET[name], abs=1.5e-3)
    assert np.all(model.rotors[:, 2] < 0)
    reach = np.max(np.abs(model.rotors[:, :2])) + 0.05
    assert np.max(np.abs(frame[:, :2])) < reach


@pytest.mark.parametrize("name", ["x500", "iris"])
def test_a_model_is_light_enough_for_64_drones(models, name):
    """The triangles in the .glb (its index arrays) are the catalogue's,
    at most TRIANGLES; plain colours, no textures to fetch."""
    model = models[name]
    scene, _ = read_glb(MODELS / model.file)
    triangles = sum(
        scene["accessors"][p["indices"]]["count"] // 3
        for mesh in scene["meshes"]
        for p in mesh["primitives"]
    )
    assert triangles == model.triangles <= TRIANGLES
    assert "images" not in scene and "textures" not in scene
    assert (MODELS / model.file).stat().st_size < 1_000_000


def test_a_model_is_chosen_by_the_drone_s_shape(models):
    """By shape, not by name (a recording keeps its drone's shape): each
    drone file's shape gets its model; rotors 2 mm away, or spins the other
    way round, get none."""
    for name in DRONES:
        assert model_for(shape_of(name)).name == name
    shape = shape_of("x500")
    moved = shape.rotors.copy()
    moved[0, 0] += 0.002
    assert model_for(DroneShape(moved, shape.spins, 0.14, shape.hitbox_centers,
                                shape.hitbox_radii)) is None  # fmt: skip
    swapped = DroneShape(shape.rotors, -shape.spins, 0.14, shape.hitbox_centers,
                         shape.hitbox_radii)  # fmt: skip
    assert model_for(swapped) is None
    assert model_for(shape, models=[]) is None
    assert catalogue(ROOT / "courses") == []  # a folder with no models.json


def test_read_glb_refuses_what_is_not_one(tmp_path):
    path = tmp_path / "x.glb"
    path.write_bytes(b"not a glb at all")
    with pytest.raises(ValueError):
        read_glb(path)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 99))
    with pytest.raises(ValueError):
        read_glb(path)  # its length is not the file's
    scene, _ = read_glb(MODELS / "x500.glb")
    node = scene["nodes"][node_index(scene, "rotor_0")]
    node["matrix"][0] = 2.0  # scaled along x
    with pytest.raises(ValueError):
        node_translation(scene, "rotor_0")  # read as placed only
    node.pop("matrix")
    node["rotation"] = [0.0, 0.0, 0.7071, 0.7071]
    with pytest.raises(ValueError):
        node_translation(scene, "rotor_0")


def _get(url: str) -> tuple[bytes, str]:
    with urllib.request.urlopen(url, timeout=10) as answer:
        return answer.read(), answer.headers["Content-Type"]


def test_the_server_hands_each_drone_its_model():
    """/api/drone names the model (or none), /models/ sends it, and nothing
    outside tribuna/models."""
    assert drone_json(shape_of("x500"))["spins"] == [1, 1, -1, -1]
    assert drone_json(shape_of("x500"))["model"] == {
        "file": "models/x500.glb",
        "name": "x500",
    }
    shape = shape_of("iris")
    other = DroneShape(shape.rotors * 1.1, shape.spins, 0.1, shape.hitbox_centers,
                       shape.hitbox_radii)  # fmt: skip
    assert drone_json(other)["model"] is None
    course = load_course(ROOT / "courses" / "first_course.yaml")
    drone = load_drone(ROOT / DRONES["x500"])
    server, url = start(preview(course, drone))
    try:
        data = json.loads(_get(url + "api/drone?index=0")[0])
        assert data["model"]["file"] == "models/x500.glb"
        body, kind = _get(url + data["model"]["file"])
        assert kind == "model/gltf-binary"
        assert body == (MODELS / "x500.glb").read_bytes()
        for wrong in ("models/../web/build.json", "models/nothing.glb"):
            with pytest.raises(urllib.error.HTTPError):
                _get(url + wrong)
    finally:
        server.shutdown()
