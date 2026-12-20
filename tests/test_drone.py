"""Drone files (picadero.drone, phase 15): drones/iris.yaml is the code's Iris
number for number; a drone written back and read again is the same drone;
positions in flu and frd agree; the parts a file can leave out get their
defaults and say where those come from; the landing gear and the hitbox are
built as the file says (checked by hand); and every mistake in a file is an
error that names its place."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.core.environment import GRAVITY
from jineta.core.strict import FileError
from jineta.jinete.profiles import (
    IRIS,
    IRIS_GAINS,
    IRIS_HITBOX,
    IRIS_LANDING_GEAR,
)
from jineta.jinete.px4 import PX4RateParams, px4_parameter_names
from jineta.picadero.drone import (
    DEFAULT_SOURCES,
    IRIS_DRONE,
    SECTIONS,
    DroneError,
    drone_from_dict,
    drone_to_dict,
    load_drone,
)
from jineta.picadero.randomization import NARROWED, NONE, Randomization

ROOT = Path(__file__).resolve().parent.parent
IRIS_FILE = ROOT / "drones" / "iris.yaml"


def iris_data() -> dict:
    return yaml.safe_load(IRIS_FILE.read_text(encoding="utf-8"))


def without_sources(data: dict) -> dict:
    return {
        key: (
            {k: v for k, v in value.items() if k != "source"}
            if isinstance(value, dict)
            else value
        )
        for key, value in data.items()
    }


# ---- the Iris ---------------------------------------------------------------------


def test_the_iris_file_is_the_codes_iris_number_for_number():
    drone = load_drone(IRIS_FILE)
    params, gains, gear, hitbox = drone.profile
    assert drone.name == "Iris"
    assert params.mass == IRIS.mass
    np.testing.assert_array_equal(params.inertia, IRIS.inertia)
    for mine, theirs in zip(params.rotors, IRIS.rotors, strict=True):
        np.testing.assert_array_equal(mine.position, theirs.position)
        assert mine.spin == theirs.spin
    for name in (
        "thrust_coefficient",
        "moment_constant",
        "max_rotor_speed",
        "rotor_drag_coefficient",
        "reference_density",
        "motor_time_constant_up",
        "motor_time_constant_down",
        "propeller_radius",
    ):
        assert getattr(params, name) == getattr(IRIS, name), name
    np.testing.assert_array_equal(params.body_drag_area, IRIS.body_drag_area)
    np.testing.assert_array_equal(gear.points, IRIS_LANDING_GEAR.points)
    assert gear.stiffness == IRIS_LANDING_GEAR.stiffness
    assert gear.damping == IRIS_LANDING_GEAR.damping
    assert gear.friction == IRIS_LANDING_GEAR.friction
    assert gear.slip_speed == IRIS_LANDING_GEAR.slip_speed
    np.testing.assert_array_equal(hitbox.centers, IRIS_HITBOX.centers)
    np.testing.assert_array_equal(hitbox.radii, IRIS_HITBOX.radii)
    for loop in ("rate", "attitude", "velocity"):
        mine, theirs = getattr(gains, loop), getattr(IRIS_GAINS, loop)
        for name, value in vars(theirs).items():
            np.testing.assert_array_equal(getattr(mine, name), value, err_msg=name)
    assert drone.px4 == PX4RateParams()
    assert drone.ranges == NARROWED
    # The code's Iris as a drone is the same, but for where it says it comes from.
    assert without_sources(drone_to_dict(drone)) == without_sources(
        drone_to_dict(IRIS_DRONE)
    )


def test_every_section_of_the_iris_file_names_its_source():
    drone = load_drone(IRIS_FILE)
    assert set(drone.sources) == set(SECTIONS)
    assert "iris.sdf.jinja" in drone.sources["vehicle"]
    assert "NARROWED" in drone.sources["ranges"]


# ---- written back ------------------------------------------------------------------


def test_a_drone_written_back_is_the_same_drone_through_json_and_yaml():
    drone = load_drone(IRIS_FILE)
    data = drone_to_dict(drone)
    assert drone_from_dict(data).same_as(drone)
    assert drone_from_dict(json.loads(json.dumps(data))).same_as(drone)
    assert drone_from_dict(yaml.safe_load(yaml.safe_dump(data))).same_as(drone)
    assert data["frame"] == "frd" and "spheres" in data["hitbox"]
    assert data["px4"]["THR_MDL_FAC"] == 1.0
    assert not drone.same_as(drone_from_dict({**data, "name": "Other"}))


def test_a_drone_with_its_own_numbers_round_trips():
    data = iris_data()
    data["vehicle"]["inertia"] = [
        [0.03, 0.0, -0.001],
        [0.0, 0.03, 0.0],
        [-0.001, 0.0, 0.05],
    ]
    data["px4"] = {"source": "my PX4", "MC_ROLLRATE_P": 0.2, "IMU_GYRO_CUTOFF": 60.0}
    data["ranges"] = {"source": "measured", "preset": "phase12", "latency": [0.0, 0.01]}
    drone = drone_from_dict(data)
    again = drone_from_dict(drone_to_dict(drone))
    assert again.same_as(drone)
    # Every number of the vehicle, not only what the written form shows.
    for name, value in vars(drone.profile.params).items():
        if name == "rotors":
            continue
        np.testing.assert_array_equal(
            getattr(again.profile.params, name), value, err_msg=name
        )
    np.testing.assert_array_equal(
        again.profile.params.inertia, drone.profile.params.inertia
    )
    assert again.px4 == drone.px4 and again.ranges == drone.ranges


# ---- frames, defaults, parts built by hand ------------------------------------------


def flip(point: list) -> list:
    return [point[0], -point[1], -point[2]]


def test_flu_and_frd_give_the_same_drone():
    flu = iris_data()
    flu["hitbox"]["boxes"][0]["center"] = [0.01, 0.02, 0.03]
    flu["hitbox"]["spheres"] = [{"center": [0.1, 0.2, 0.3], "radius": 0.05}]
    frd = copy.deepcopy(flu)
    frd["frame"] = "frd"
    for rotor in frd["vehicle"]["rotors"]:
        rotor["position"] = flip(rotor["position"])
    frd["hitbox"]["boxes"][0]["center"] = flip([0.01, 0.02, 0.03])
    frd["hitbox"]["spheres"][0]["center"] = flip([0.1, 0.2, 0.3])
    a, b = drone_from_dict(flu), drone_from_dict(frd)
    assert a.same_as(b)
    # The box moved: its spheres' centres are the plain box's plus its centre.
    plain = drone_from_dict(iris_data()).profile.hitbox
    moved = a.profile.hitbox
    np.testing.assert_allclose(
        moved.centers[4:13], plain.centers[4:] + np.array([0.01, -0.02, -0.03])
    )
    np.testing.assert_allclose(moved.centers[13], [0.1, -0.2, -0.3])


def test_positions_from_another_point_than_the_centre_of_mass():
    """With `center_of_mass` every position of the file (rotors, the gear's
    points, the hitbox's boxes and spheres) is measured from the file's
    origin: the same drone as one given from its centre of mass. A box
    without a centre (the gear's `box`, a hitbox box) is centred on the
    origin."""
    offset = np.array([0.01, 0.02, 0.03])  # the centre of mass, flu
    data = iris_data()
    data["hitbox"]["spheres"] = [{"center": [0.1, 0.0, 0.0], "radius": 0.05}]
    data["hitbox"]["boxes"][0]["center"] = [0.0, 0.0, 0.0]
    centred = drone_from_dict(data)
    moved = copy.deepcopy(data)
    moved["center_of_mass"] = offset.tolist()
    for rotor in moved["vehicle"]["rotors"]:
        rotor["position"] = (np.array(rotor["position"]) + offset).tolist()
    moved["hitbox"]["boxes"][0]["center"] = offset.tolist()
    moved["hitbox"]["spheres"][0]["center"] = (
        offset + np.array([0.1, 0.0, 0.0])
    ).tolist()
    del moved["landing_gear"]["box"]
    points = flip_all(centred.profile.gear.points) + offset
    moved["landing_gear"]["points"] = points.tolist()
    same = drone_from_dict(moved)
    p, q = same.profile, centred.profile
    for mine, theirs in zip(p.params.rotors, q.params.rotors, strict=True):
        np.testing.assert_allclose(mine.position, theirs.position, atol=1e-15)
    np.testing.assert_allclose(p.gear.points, q.gear.points, atol=1e-15)
    np.testing.assert_allclose(p.hitbox.centers, q.hitbox.centers, atol=1e-15)
    # The gear's box is centred on the origin: its corners move with it.
    boxed = copy.deepcopy(data)
    boxed["center_of_mass"] = offset.tolist()
    np.testing.assert_allclose(
        drone_from_dict(boxed).profile.gear.points,
        q.gear.points - flip_all(offset[None])[0],
        atol=1e-15,
    )


def flip_all(points: np.ndarray) -> np.ndarray:
    return np.asarray(points) * [1.0, -1.0, -1.0]


def test_left_out_the_gains_px4_and_ranges_are_the_defaults_and_say_so():
    data = iris_data()
    for key in ("gains", "px4", "ranges"):
        del data[key]
    drone = drone_from_dict(data)
    assert drone.profile.gains is IRIS_GAINS
    assert drone.px4 == PX4RateParams()
    assert drone.ranges == NARROWED
    for key in ("gains", "px4", "ranges"):
        assert drone.sources[key] == DEFAULT_SOURCES[key]


def test_the_position_loops_gain_is_read_written_and_px4s_when_left_out():
    """`gains.position` (phase 16): optional, PX4's MPC_XY_P and MPC_Z_P left
    out; read strictly; written back."""
    data = iris_data()
    assert drone_from_dict(data).profile.gains.position.kp.tolist() == [0.95, 0.95, 1.0]
    del data["gains"]["position"]
    left_out = drone_from_dict(data).profile.gains.position
    assert left_out.kp.tolist() == [0.95, 0.95, 1.0]
    data["gains"]["position"] = {"kp": [1.2, 1.2, 1.5]}
    drone = drone_from_dict(data)
    assert drone.profile.gains.position.kp.tolist() == [1.2, 1.2, 1.5]
    assert drone_to_dict(drone)["gains"]["position"] == {"kp": [1.2, 1.2, 1.5]}
    assert drone_from_dict(drone_to_dict(drone)).same_as(drone)
    assert not drone.same_as(drone_from_dict(iris_data()))
    for wrong, message in (
        ({"kp": [1.0, 1.0]}, r"gains\.position\.kp"),
        ({"kp": [1.0, 1.0, 1.0], "ki": 1}, r"gains\.position"),
        ({"kp": [1.0, -1.0, 1.0]}, r"gains\.position"),
    ):
        data["gains"]["position"] = wrong
        with pytest.raises(DroneError, match=message):
            drone_from_dict(data)


def test_a_px4_section_keeps_the_defaults_it_does_not_name():
    data = iris_data()
    data["px4"] = {"source": "tuned", "MC_ROLLRATE_K": 1.2, "MC_YR_INT_LIM": 0.2}
    px4 = drone_from_dict(data).px4
    assert px4.k == (1.2, 1.0, 1.0)
    assert px4.integral_limit == (0.3, 0.3, 0.2)
    assert px4.p == PX4RateParams().p
    assert PX4RateParams.from_px4(px4.to_px4()) == px4
    assert set(px4.to_px4()) == set(px4_parameter_names())
    with pytest.raises(ValueError, match="not a parameter of PX4's rate loop: MC_X"):
        PX4RateParams.from_px4({"MC_X": 1.0})


def test_ranges_from_a_preset_with_some_changed():
    data = iris_data()
    data["ranges"] = {"source": "s", "preset": "phase12", "mass": [0.8, 1.2]}
    ranges = drone_from_dict(data).ranges
    assert ranges == Randomization(mass=(0.8, 1.2))
    data["ranges"] = {"source": "s", "preset": "none"}
    assert drone_from_dict(data).ranges == NONE
    data["ranges"] = {"source": "s", "latency": [0.0, 0.01]}  # on the narrowed
    assert drone_from_dict(data).ranges.latency == (0.0, 0.01)
    assert drone_from_dict(data).ranges.mass == NARROWED.mass


def test_the_gear_sinks_as_asked_or_takes_its_springs():
    data = iris_data()
    gear = drone_from_dict(data).profile.gear
    # Four springs carry the weight: 4 k sink = m g.
    assert 4 * gear.stiffness * 0.001 == pytest.approx(IRIS.mass * GRAVITY)
    # Damping ratio 0.5 of the whole bounce: 4 c = 2 x 0.5 sqrt(4 k m).
    assert 4 * gear.damping == pytest.approx(np.sqrt(4 * gear.stiffness * IRIS.mass))
    data["landing_gear"] = {
        "source": "s",
        "points": [[0.1, 0.1, -0.05], [-0.1, 0.0, -0.05]],  # flu: below
        "stiffness": 3000.0,
        "damping": 20.0,
        "friction": 0.8,
        "slip_speed": 0.1,
    }
    gear = drone_from_dict(data).profile.gear
    np.testing.assert_array_equal(gear.points, [[0.1, -0.1, 0.05], [-0.1, 0.0, 0.05]])
    assert (gear.stiffness, gear.damping, gear.friction) == (3000.0, 20.0, 0.8)


def test_the_hitbox_covers_its_box_and_its_rotors():
    data = iris_data()
    data["hitbox"]["boxes"][0]["center"] = [0.0, 0.0, 0.1]
    hitbox = drone_from_dict(data).profile.hitbox
    size = np.array([0.47, 0.47, 0.11])
    corners = np.array(
        [[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    ) * (size / 2) + [0.0, 0.0, -0.1]
    assert np.all(hitbox.contains(corners))
    assert not np.any(hitbox.contains(corners * 1.2))
    rims = [rotor.position + np.array([0.128, 0.0, 0.0]) for rotor in IRIS.rotors]
    assert np.all(hitbox.contains(rims))


# ---- mistakes -----------------------------------------------------------------------


def broken(change) -> str:
    """The message of the error a changed Iris file gives."""
    data = iris_data()
    change(data)
    with pytest.raises(DroneError) as error:
        drone_from_dict(data)
    return str(error.value)


def setter(path: str, value):
    def change(data: dict) -> None:
        *keys, last = path.split(".")
        node = data
        for key in keys:
            node = node[int(key)] if key.isdigit() else node[key]
        if value is DELETE:
            del node[last]
        else:
            node[last] = value

    return change


DELETE = object()


@pytest.mark.parametrize(
    "path, value, message",
    [
        ("colour", "red", "drone: unknown key 'colour'"),
        ("name", DELETE, "drone: missing key 'name'"),
        ("name", " ", "name: must be a non-empty text"),
        ("frame", "enu", "frame: 'enu' is not one of frd, flu"),
        ("vehicle.source", DELETE, "vehicle: missing key 'source'"),
        ("vehicle.source", "", "vehicle.source: must be a non-empty text"),
        ("vehicle.mass", -1.0, "vehicle.mass: must be > 0"),
        ("vehicle.mass", "1e-3", "write 1.0e-3"),
        ("vehicle.inertia", [1.0, 2.0], "vehicle.inertia: must be its diagonal"),
        ("vehicle.inertia", [1.0, 1.0, 3.0], "vehicle.inertia: principal moments"),
        ("vehicle.rotors.2.spin", "left", "vehicle.rotors[2].spin: 'left'"),
        ("vehicle.rotors.1.position", [0.1, 0.2], "vehicle.rotors[1].position"),
        ("vehicle.rotors.0.size", 5, "vehicle.rotors[0]: unknown key 'size'"),
        ("vehicle.rotors", [], "vehicle.rotors: must be a list of at least 1"),
        ("vehicle.wings", 2, "vehicle: unknown key 'wings'"),
        ("landing_gear.points", [[0, 0, 0]], "give either 'box'"),
        ("landing_gear.stiffness", 10.0, "give either 'sink'"),
        ("landing_gear.friction", DELETE, "landing_gear: missing key 'friction'"),
        ("landing_gear.box", [0.4, 0.0, 0.1], "landing_gear.box: every side"),
        ("hitbox.rotors", {"thick": 1}, "hitbox.rotors: unknown key 'thick'"),
        ("hitbox.boxes.0.divisions", [3, 0, 1], "hitbox.boxes[0].divisions[1]"),
        ("hitbox.boxes.0.divisions", [3, 1.5, 1], "must be a whole number"),
        ("hitbox.spheres", [{"center": [0, 0, 0], "radius": 0}], "spheres[0].radius"),
        ("gains.rate.kp", [1.0, 2.0], "gains.rate.kp: must be a list of 3"),
        ("gains.velocity.max_tilt_deg", 95, "gains.velocity: max_tilt"),
        ("px4.MC_ROLLRATE_X", 1.0, "px4: unknown key 'MC_ROLLRATE_X'"),
        ("px4.THR_MDL_FAC", 0.3, "px4.THR_MDL_FAC: Jineta's rotors"),
        ("px4.IMU_GYRO_CUTOFF", -1.0, "px4: gyro_cutoff must be >= 0"),
        ("ranges.preset", "wide", "ranges.preset: 'wide' is not one of"),
        ("ranges.mass", [1.1, 0.9], "ranges: mass must be a range"),
        ("ranges.weight", [0.9, 1.1], "ranges: unknown key 'weight'"),
    ],
)
def test_a_mistake_says_where_it_is(path, value, message):
    assert message in broken(setter(path, value))


def test_a_hitbox_needs_something_and_its_rotors_a_propeller():
    def empty(data: dict) -> None:
        data["hitbox"] = {"source": "s"}

    assert "give at least one of rotors, boxes, spheres" in broken(empty)

    def no_radius(data: dict) -> None:
        del data["vehicle"]["propeller_radius"]

    assert "hitbox.rotors: the vehicle needs its propeller_radius" in broken(no_radius)


def test_a_file_says_its_name_and_bad_yaml_is_an_error(tmp_path):
    path = tmp_path / "mine.yaml"
    data = iris_data()
    data["vehicle"]["mass"] = 0
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(DroneError, match=r"mine\.yaml: vehicle\.mass: must be > 0"):
        load_drone(path)
    path.write_text("name: [unclosed", encoding="utf-8")
    with pytest.raises(DroneError, match="not valid YAML"):
        load_drone(path)
    assert issubclass(DroneError, FileError) and issubclass(DroneError, ValueError)
