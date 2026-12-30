"""What a drone built from parts looks like (phase 22b, `guarnes.look`): the drawing
is what the physics has, and changes nothing of it; a drone's parts travel with it,
from its file to an agent's world and to a recording, and every screen draws the same.
The shapes themselves are tested in JavaScript (tests/web/parts.mjs)."""

import ast
import copy
import json
import os
import shutil
import subprocess
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.campo.course import load_course
from jineta.core.strict import FileError
from jineta.guarnes.build import assemble, contents, recipe_from_dict
from jineta.guarnes.catalog import catalog, read_catalog
from jineta.guarnes.look import look_of
from jineta.picadero.drone import drone_from_dict, drone_to_dict, load_drone
from jineta.picadero.realism import LAB
from jineta.picadero.recording import (
    drone_shape,
    read_recording,
    recording_from_dict,
    recording_to_dict,
    write_recording,
)
from jineta.picadero.world import World, world_from_dict, world_to_dict
from tribuna.models import look_for
from tribuna.preview import preview
from tribuna.server import drone_json, shape_id

ROOT = Path(__file__).resolve().parents[1]
FIRST = load_course(ROOT / "courses" / "first_course.yaml")
CATALOG = ROOT / "jineta" / "guarnes" / "catalog.yaml"
BUILDS = list(catalog().builds)


@cache
def made(name: str):
    return assemble(recipe_from_dict(catalog().builds[name]))


def uneven():
    """The 10 inch with its battery and its computer out of the middle."""
    build = copy.deepcopy(catalog().builds["10 inch"])
    build["battery"].update(forward=0.03, right=-0.02)
    build["loads"][0].update(forward=-0.01, right=0.03)
    return assemble(recipe_from_dict(build))


@cache
def built(name: str):
    """The drone of a build, read from its file."""
    return drone_from_dict(json.loads(json.dumps(contents(made(name), name))))


def raw() -> dict:
    return copy.deepcopy(yaml.safe_load(CATALOG.read_text(encoding="utf-8")))


# ---- only the drawing changes --------------------------------------------------------


@pytest.mark.parametrize("name", BUILDS)
def test_the_numbers_are_those_of_before(name):
    """Every number of the five drones' files (mass, inertia, rotors, gear, hitbox,
    gains) as they were last measured in flight: the numbers of phase 22c. Whoever
    changes one on purpose flies them again and writes the file anew."""
    path = ROOT / "tests" / "data" / "hangar_builds.json"
    before = json.loads(path.read_text(encoding="utf-8"))[name]

    def same(a, b, where=""):
        assert type(a) is type(b) or {type(a), type(b)} <= {int, float}, where
        if isinstance(a, dict):
            assert list(a) == list(b), where
            for key in a:
                same(a[key], b[key], f"{where}.{key}")
        elif isinstance(a, list):
            assert len(a) == len(b), where
            for i, (x, y) in enumerate(zip(a, b, strict=True)):
                same(x, y, f"{where}[{i}]")
        elif isinstance(a, float):
            assert a == pytest.approx(b, rel=1e-5, abs=1e-9), where
        else:
            assert a == b, where

    same(json.loads(json.dumps(contents(made(name), name))), before)


def test_no_number_depends_on_how_a_part_looks():
    """The looks of all the frames and motors changed for others': the same files."""
    data = raw()
    x650 = data["frames"]["holybro_x650"]["look"]
    for key in ("holybro_x500_v2", "tarot_650_sport"):
        data["frames"][key]["look"] = copy.deepcopy(x650)
    for pair in data["pairs"].values():
        motor, propeller = pair["look"]["motor"], pair["look"]["propeller"]
        motor.update(height=90.0, stator=[10, 2], spokes=9, shell="ff0000")
        propeller.update(pitch=9.0, blades=5, chord=0.1, fix="self", made="carbon")
    other = read_catalog(data)
    for name, build in catalog().builds.items():
        recipe = recipe_from_dict(build)
        changed = assemble(recipe, other)
        assert contents(changed, name) == contents(made(name), name)
        assert look_of(changed) != look_of(made(name))


@pytest.mark.parametrize("name", BUILDS)
def test_it_is_drawn_where_the_physics_has_it(name):
    drone, look = made(name), look_of(made(name))
    of = {}
    for solid in drone.solids:
        of.setdefault(solid.role, []).append(solid)
    pair = drone.power.pair
    motor, propeller = look["motor"], look["propeller"]
    assert (motor["diameter"], motor["body"]) == pytest.approx(pair.motor_size)
    assert propeller["diameter"] == pytest.approx(pair.diameter)
    for rotor, solid, flown in zip(
        look["rotors"], of["motor"], drone.params.rotors, strict=True
    ):
        x, y, z = rotor["at"]
        at = np.array([x, y, rotor["hub"]]) - look["center"]
        np.testing.assert_allclose(at, flown.position, atol=2e-6)
        assert rotor["spin"] == flown.spin
        # The motor stands on the arm: its bottom, which is down (+z).
        assert z == pytest.approx(solid.position[2] + pair.motor_size[1] / 2, abs=1e-6)
    boxes = [(look["battery"], of["battery"][0])]
    boxes += list(zip(look["loads"], of.get("load", []), strict=True))
    boxes += [(look["autopilot"], next(s for s in of["board"] if s.name != "ESCs"))]
    for box, solid in boxes:
        np.testing.assert_allclose(box["size"], solid.size, atol=1e-6)
        np.testing.assert_allclose(box["at"], solid.position, atol=1e-6)
    kinds = {"jetson_orin_nano": "computer", "own": "box"}
    assert [b["kind"] for b in look["loads"]] == [
        kinds[load.part] for load in drone.recipe.loads
    ]
    assert (look["esc"] is None) == (name in ("10 inch", "14 inch", "15 inch"))
    assert look["ground"] == pytest.approx(drone.ground)


def test_a_motor_is_no_taller_than_its_maker_says():
    """The physics has a motor up to where the propeller sits; what is left of its
    maker's height is the shaft, on the motors whose propeller is held by a nut."""
    for power in catalog().pairs.values():
        body = power.pair.motor_size[1]
        height = power.look["motor"].get("height", body)
        if power.look["propeller"]["fix"] == "nut":
            assert 0.010 < height - body < 0.016, power.key  # an M5 of about 12 mm
        else:
            assert body == pytest.approx(height), power.key
        stator, tall = power.look["motor"]["stator"]
        assert stator < power.pair.motor_size[0] and tall < body


# ---- a look is read strictly ---------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "words"),
    [
        (lambda d: d["frames"]["holybro_x500_v2"].pop("look"), "look"),
        (
            lambda d: d["frames"]["holybro_x500_v2"]["look"].pop("source"),
            "frames.holybro_x500_v2.look",
        ),
        (
            lambda d: d["frames"]["holybro_x500_v2"]["look"]["joints"].update(
                front="b"
            ),
            "look.joints.front: 'b' is not a colour",
        ),
        (
            lambda d: d["frames"]["holybro_x500_v2"]["look"]["mount"].update(top="tin"),
            "look.mount.top: must be one of nylon, carbon",
        ),
        (
            lambda d: d["frames"]["holybro_x650"]["look"]["plates"]["top"][
                "outline"
            ].append([1, -2, 0]),
            "plates.top.outline: only its right side is written",
        ),
        (
            lambda d: d["frames"]["holybro_x650"]["look"]["plates"]["top"][
                "holes"
            ].append([1, 2]),
            r"plates.top.holes\[9\]",
        ),
        (
            lambda d: d["pairs"]["f90_kv1300_gf7042"]["look"]["propeller"].update(
                fix="glue"
            ),
            "look.propeller.fix: must be one of nut, self, plate",
        ),
        (
            lambda d: d["pairs"]["f90_kv1300_gf7042"]["look"]["motor"].update(spin=1),
            "f90_kv1300_gf7042.look.motor",
        ),
        (
            lambda d: d["loads"]["jetson_orin_nano"].update(look="cat"),
            "loads.jetson_orin_nano.look: must be box or computer",
        ),
    ],
)
def test_a_look_is_read_strictly(change, words):
    data = raw()
    change(data)
    with pytest.raises(FileError, match=words):
        read_catalog(data)


def test_colours_that_yaml_reads_as_numbers():
    data = raw()
    data["pairs"]["mn3508_kv380_p14x48"]["look"]["motor"].update(shell=12, ring=232427)
    look = read_catalog(data).pairs["mn3508_kv380_p14x48"].look["motor"]
    assert (look["shell"], look["ring"]) == ("000012", "232427")


# ---- a drone's parts travel with it --------------------------------------------------


def test_a_drone_keeps_its_parts():
    drone = built("10 inch")
    recipe = recipe_from_dict(catalog().builds["10 inch"])
    assert drone.build == recipe
    again = drone_from_dict(json.loads(json.dumps(drone_to_dict(drone))))
    assert again.build == recipe and again.same_as(drone)
    # An agent takes its drone with it.
    world = World(FIRST, drone, LAB)
    back = world_from_dict(json.loads(json.dumps(world_to_dict(world))))
    assert back.drone.build == recipe
    # The bundled ones were not built here, and say nothing of it.
    for name in ("iris", "x500"):
        bundled = load_drone(ROOT / "drones" / f"{name}.yaml")
        assert bundled.build is None and "build" not in drone_to_dict(bundled)


def test_a_recording_keeps_the_parts_and_one_from_before_opens(tmp_path):
    drone = built("5 inch")
    recording = preview(FIRST, drone)
    path = write_recording(tmp_path, "one", recording)
    again = read_recording(path)
    assert again.shape.build == drone.build
    assert drone_json(again.shape)["look"] == look_of(made("5 inch"))
    # A file from before phase 22b has no parts: its drone is drawn from its shape.
    data = recording_to_dict(recording)
    del data["shape"]["build"]
    old = recording_from_dict(data)
    assert old.shape.build is None
    sent = drone_json(old.shape)
    assert sent["look"] is None and sent["model"] is None and sent["frame"]["index"]
    assert shape_id(old.shape) != shape_id(again.shape)
    # One whose parts cannot be read says where.
    data["shape"]["build"] = {"frame": "x"}
    with pytest.raises(ValueError, match=r"shape\.build"):
        recording_from_dict(data)


def test_parts_that_are_no_longer_the_drone_s_are_not_drawn():
    drone = built("7 inch")
    shape = drone_shape(drone.profile, drone.build)
    assert look_for(shape) == look_of(made("7 inch"))
    # Without its parts; with one that is not in the catalogue; with its rotors, its
    # spins or its propellers changed by hand in the file.
    gone = replace(drone.build, frame="sold_out")
    moved = np.array(shape.rotors) + np.array([0.002, 0.0, 0.0])
    for other in (
        replace(shape, build=None),
        replace(shape, build=gone),
        replace(shape, rotors=moved),
        replace(shape, spins=-np.array(shape.spins)),
        replace(shape, propeller_radius=shape.propeller_radius + 0.002),
    ):
        assert look_for(other) is None
        assert drone_json(other)["look"] is None


def test_the_bundled_drones_keep_px4_s_models():
    for name in ("iris", "x500"):
        drone = load_drone(ROOT / "drones" / f"{name}.yaml")
        sent = drone_json(preview(FIRST, drone).shape)
        assert sent["model"]["name"] == name and sent["look"] is None
    sent = drone_json(preview(FIRST, built("10 inch")).shape)
    assert sent["model"] is None and sent["look"]["frame"]["legs"]


def test_whatever_records_a_drone_says_its_parts():
    """Every call to `drone_shape` outside the tests gives the drone's parts: one
    forgotten would draw the same drone another way on some screen."""
    calls = 0
    for folder in ("jineta", "tribuna", "estribo", "taller", "riendas", "examples"):
        for path in (ROOT / folder).rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                name = getattr(getattr(node, "func", None), "id", "")
                if isinstance(node, ast.Call) and name == "drone_shape":
                    calls += 1
                    assert len(node.args) + len(node.keywords) == 2, path
    assert calls >= 9


# ---- the shapes ----------------------------------------------------------------------


@pytest.mark.skipif(
    shutil.which("node") is None
    or not (ROOT / "tribuna" / "app" / "node_modules" / "three").is_dir(),
    reason="needs Node.js and the page's packages (npm ci in tribuna/app)",
)
def test_the_shapes(tmp_path):
    """tests/web/parts.mjs, with the looks of the five drones, of one whose centre
    of mass is out of its middle, and what every propeller weighs."""
    drones = {
        name: dict(
            look=look_of(drone),
            rotors=[r.position.tolist() for r in drone.params.rotors],
        )
        for name, drone in [*((n, made(n)) for n in BUILDS), ("uneven", uneven())]
    }
    propellers = [
        dict(
            name=key,
            look=dict(diameter=power.pair.diameter, **power.look["propeller"]),
            mass=power.pair.propeller_mass,
        )
        for key, power in catalog().pairs.items()
    ]
    path = tmp_path / "drones.json"
    path.write_text(
        json.dumps(dict(drones=drones, propellers=propellers)), encoding="utf-8"
    )
    done = subprocess.run(
        ["node", "--test", ROOT / "tests" / "web" / "parts.mjs"],
        capture_output=True, encoding="utf-8", env={**os.environ, "DRONES": str(path)},
    )  # fmt: skip
    assert done.returncode == 0, done.stdout + done.stderr
