"""Drones made of parts (guarnes.catalog and guarnes.build, phase 22): the
catalogue is read strictly and every part says where its numbers come from; a
drone's mass is its parts', its centre and inertia move as they should when the
battery does; the X500 comes out as PX4 has it; the drone file it becomes is read
back as the same drone, stands still on the floor and has every part inside its
hitbox; and what cannot fly or be built says why."""

import copy
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.core.strict import FileError
from jineta.guarnes import powertrain
from jineta.guarnes.build import (
    Load,
    Place,
    Recipe,
    assemble,
    contents,
    drone_yaml,
    hover_shares,
    recipe_from_dict,
)
from jineta.guarnes.catalog import catalog, read_catalog
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.stability import jacobian
from jineta.picadero.drone import drone_from_dict, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.teacher import MEASURE_SEED, AutoTeacher, teacher_lab
from jineta.picadero.training import fly

ROOT = Path(__file__).resolve().parent.parent
CATALOG = ROOT / "jineta" / "guarnes" / "catalog.yaml"
RECIPES = {name: recipe_from_dict(b) for name, b in catalog().builds.items()}
MADE = {name: assemble(recipe) for name, recipe in RECIPES.items()}
X500 = RECIPES["10 inch"]


def listed() -> dict:
    return yaml.safe_load(CATALOG.read_text(encoding="utf-8"))


def through_the_file(made, name="Drone"):
    """The drone a user gets: written as text, read back by Fly."""
    return drone_from_dict(yaml.safe_load(drone_yaml(contents(made, name))))


# ---- the catalogue -----------------------------------------------------------------


def test_every_part_says_where_its_numbers_come_from():
    parts = catalog()
    for group in (parts.frames, parts.pairs, parts.batteries, parts.loads):
        for part in group.values():
            assert len(part.source) > 20 and part.name


def test_the_catalogue_is_in_si_units():
    parts = catalog()
    x500 = parts.frames["holybro_x500_v2"]
    assert x500.wheelbase == pytest.approx(0.5) and x500.mass == pytest.approx(0.61)
    assert x500.propeller == pytest.approx(0.2794)
    pair = parts.pairs["air2216_kv920_t1045"].pair
    assert pair.diameter == pytest.approx(0.254)
    assert pair.motor_mass == pytest.approx(0.064)
    pack = parts.batteries["tattu_5200_4s"]
    assert pack.battery.capacity == pytest.approx(5.2)
    assert pack.size == pytest.approx((0.133, 0.045, 0.0335))


def _wrong(path, value):
    data = listed()
    at = data
    for key in path[:-1]:
        at = at[key]
    if value is None:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return data


F, P, B = "holybro_x500_v2", "air2216_kv920_t1045", "tattu_5200_4s"


@pytest.mark.parametrize(
    "path, value, message",
    [
        (("frames", F, "source"), None, f"frames.{F}"),
        (("frames", F, "mass"), -1, f"frames.{F}.mass"),
        (("frames", F, "escs", "where"), "nose", f"frames.{F}.escs.where"),
        (("frames", F, "colour"), "red", "colour"),
        (("pairs", P, "bench", 0), [30, 16], rf"pairs.{P}.bench\[0\]"),
        (("pairs", P, "motor", "kv"), 400, f"pairs.{P}"),
        (("batteries", B, "cells"), 0, f"batteries.{B}.cells"),
        (("batteries", B, "size"), [10, 0, 10], f"batteries.{B}.size"),
        (("loads", "own", "mass"), "heavy", "loads.own.mass"),
    ],
)
def test_a_mistake_in_the_catalogue_says_where_it_is(path, value, message):
    with pytest.raises(FileError, match=message):
        read_catalog(_wrong(path, value))


# ---- the drone ---------------------------------------------------------------------


def test_the_weight_is_the_parts():
    """10 inch: 610 frame + 84 ESCs + 100 wiring + 4 x (64 + 13) + 39.2 autopilot +
    436.5 battery + 174 computer = 1751.7 g."""
    assert MADE["10 inch"].body.mass == pytest.approx(1.7517)
    for made in MADE.values():
        assert made.weight == pytest.approx(sum(s.mass for s in made.solids) * GRAVITY)
        assert made.thrust_to_weight == pytest.approx(
            4 * made.params.max_rotor_thrust / made.weight
        )


@pytest.mark.parametrize("name", MADE)
def test_the_five_builds_have_nothing_wrong(name):
    made = MADE[name]
    assert made.problems == ()
    # All of them balanced: over the middle, every motor at the same thrust.
    np.testing.assert_allclose(made.body.center[:2], 0.0, atol=1e-12)
    np.testing.assert_allclose(
        hover_shares(made.params), 1.0 / made.thrust_to_weight, rtol=1e-9
    )


def test_the_x500_comes_out_as_px4_has_it():
    """PX4's Gazebo model weighs 2.064 kg; the hangar's X500, loaded up to that and
    built from outlines alone, has its inertia within 7 % in roll and pitch. In yaw
    it has 21 % less: the model's own yaw inertia is nearly the most a body can have
    (Izz = Ixx + Iyy, a flat one), which a drone on legs is not."""
    known = load_drone(ROOT / "drones" / "x500.yaml").profile.params
    more = known.mass - MADE["10 inch"].body.mass + 0.174
    computer = replace(X500.loads[0], mass=more)
    made = assemble(replace(X500, loads=(computer,)))
    assert made.body.mass == pytest.approx(known.mass, rel=1e-6)
    ratio = np.diag(made.body.inertia) / np.diag(known.inertia)
    np.testing.assert_allclose(ratio[:2], 1.0, atol=0.07)
    assert 0.75 < ratio[2] < 1.0
    # The rotors, of the X500 V2's real 500 mm: 176.8 mm, and the model's 174.
    ours = [r.position[:2] for r in made.params.rotors]
    theirs = [r.position[:2] for r in known.rotors]
    np.testing.assert_allclose(ours, theirs, atol=0.004)
    assert [r.spin for r in made.params.rotors] == [r.spin for r in known.rotors]


def test_a_battery_moved_forward_moves_the_centre_and_loads_the_front():
    ahead = assemble(replace(X500, battery_place=Place("bottom", 0.05, 0.0)))
    level = MADE["10 inch"]
    moved = 0.4365 / 1.7517 * 0.05
    assert ahead.body.center[0] - level.body.center[0] == pytest.approx(moved)
    shares = hover_shares(ahead.params)
    arm = 0.25 / np.sqrt(2.0)
    front, back = shares[[0, 2]], shares[[1, 3]]
    np.testing.assert_allclose(front, front[0])
    assert front[0] / back[0] == pytest.approx((arm + moved) / (arm - moved))
    # Steiner: more inertia about y and z, none about x.
    extra = 0.4365 * 0.05**2 - 1.7517 * moved**2
    change = np.diag(ahead.body.inertia - level.body.inertia)
    np.testing.assert_allclose(change, [0.0, extra, extra], atol=1e-12)


def test_the_shelves():
    top = assemble(replace(X500, battery_place=Place("top"), loads=()))
    bottom = assemble(replace(X500, battery_place=Place("bottom"), loads=()))
    # z is down: 30 mm of shelves and 33.5 of battery apart.
    moved = 0.4365 / top.body.mass * (0.030 + 0.0335)
    assert bottom.body.center[2] - top.body.center[2] == pytest.approx(moved)
    on = next(s for s in top.solids if s.role == "battery")
    # Plates 28 mm apart and 2 thick: the shelf is 15 mm from the middle.
    assert on.position[2] + on.half[2] == pytest.approx(-0.015)


@pytest.mark.parametrize("name", MADE)
def test_the_rotors_are_the_simulators(name):
    made = MADE[name]
    pair, battery, params = made.power.pair, made.pack.battery, made.params
    assert params.max_rotor_speed == powertrain.full_speed(pair, battery)
    assert params.thrust_coefficient == pair.thrust_coefficient
    assert params.motor_time_constant_up == pair.lag(
        powertrain.hover_speed(pair, made.body.mass)
    )
    np.testing.assert_allclose(params.body_drag_area, made.body.mass / 100.0)
    # Front right first, in PX4's order, above the plates.
    first = params.rotors[0].position + made.body.center
    assert first[0] > 0 and first[1] > 0 and first[2] < -made.frame.arm_height


# ---- the file ----------------------------------------------------------------------


@pytest.mark.parametrize("name", MADE)
def test_the_file_is_the_drone(name):
    made, drone = MADE[name], through_the_file(MADE[name], name)
    ours, read = made.params, drone.profile.params
    assert drone.name == name
    assert read.mass == pytest.approx(ours.mass, rel=1e-5)
    np.testing.assert_allclose(read.inertia, ours.inertia, rtol=1e-4, atol=2e-9)
    np.testing.assert_allclose(
        [r.position for r in read.rotors], [r.position for r in ours.rotors], atol=1e-6
    )
    for field in ("thrust_coefficient", "moment_constant", "max_rotor_speed",
                  "rotor_drag_coefficient", "propeller_radius"):  # fmt: skip
        assert getattr(read, field) == pytest.approx(getattr(ours, field), rel=1e-5)
    assert read.motor_time_constant_up == pytest.approx(
        ours.motor_time_constant_up, rel=1e-2
    )
    assert drone.px4 == made.rate_loop


def test_the_recipe_in_the_file_makes_the_same_drone_again():
    recipe = Recipe(
        "holybro_x500_v2", P, B, Place("bottom", 0.01, -0.005),
        (Load("own", Place("top", 0.03, 0.0), "Camera", 0.08, (0.04, 0.05, 0.03)),
         Load("jetson_orin_nano", Place("top", -0.03, 0.01))),
    )  # fmt: skip
    text = drone_yaml(contents(assemble(recipe), "Mine"), "# Written by me")
    assert text.startswith("# Written by me\n\nname: Mine\n")
    data = yaml.safe_load(text)
    assert recipe_from_dict(data["build"]) == recipe
    assert contents(assemble(recipe_from_dict(data["build"])), "Mine") == data


def test_the_recipe_does_not_fly():
    """The same drone with its `build` section or without; but a wrong one is an
    error, as anything else in the file."""
    data = contents(MADE["10 inch"], "X")
    without = {k: v for k, v in data.items() if k != "build"}
    a, b = drone_from_dict(data), drone_from_dict(without)
    np.testing.assert_array_equal(a.profile.params.inertia, b.profile.params.inertia)
    assert repr(a.profile) == repr(b.profile)
    unknown = copy.deepcopy(data)
    unknown["build"]["battery"]["part"] = "a part from another hangar"
    drone_from_dict(unknown)  # flown by its numbers
    data["build"]["battery"]["shelf"] = "side"
    with pytest.raises(FileError, match=r"build\.battery\.shelf"):
        drone_from_dict(data)


@pytest.mark.parametrize(
    "change, message",
    [
        (dict(wheels=4), "wheels"),
        (dict(frame=""), "build.frame"),
        (dict(loads=[{"part": "own", "size": [1, 2]}]), r"loads\[0\].size"),
        (dict(loads=[{"part": "own", "size": [1, 2, 0]}]), r"loads\[0\].size"),
        (dict(loads=[{"part": "own", "mass": -1}]), r"loads\[0\].mass"),
    ],
)
def test_a_mistake_in_a_recipe_says_where_it_is(change, message):
    with pytest.raises(FileError, match=message):
        recipe_from_dict({**X500.to_dict(), **change})


@pytest.mark.parametrize("what", ["frame", "pair", "battery"])
def test_a_part_the_hangar_does_not_have(what):
    with pytest.raises(FileError, match=r"has no .*'nothing'"):
        assemble(replace(X500, **{what: "nothing"}))


@pytest.mark.parametrize("name", MADE)
def test_it_stands_still_on_the_floor(name):
    """Put down on the floor from 2 mm, at the simulator's 100 Hz: it ends at rest
    at the height its file says, level, and no way of rocking or sliding grows (a
    drone on tall legs would, with the X500 file's slip speed)."""
    profile = through_the_file(MADE[name]).profile
    gear, params = profile.gear, profile.params
    rest = resting_height(gear, params.mass)
    vehicle = Multirotor(params, contact=GroundContact(gear))
    start = np.zeros(13)
    start[2], start[6], start[10] = -rest - 0.002, 1.0, 0.02
    _, states = run(vehicle.derivative, start, 0.01, 2.0, post_step=normalize_attitude)
    last = states[-1]
    assert -last[2] == pytest.approx(rest, abs=2e-4)
    assert np.max(np.abs(last[3:6])) < 1e-3 and np.max(np.abs(last[10:13])) < 1e-2
    still = np.zeros(13)
    still[2], still[6] = -rest, 1.0
    modes = np.linalg.eigvals(jacobian(lambda y: vehicle.derivative(0.0, y), still))
    z = modes * 0.01
    grows = np.abs(1.0 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
    assert np.all(grows[np.abs(modes) > 1e-6] < 0.95)
    # The floor is where the legs, or the arms, end.
    np.testing.assert_allclose(
        gear.points[:, 2] + MADE[name].body.center[2], MADE[name].ground, atol=1e-6
    )


def test_tall_legs_slide_slower():
    """The friction's rate mu g (1 + m h^2 / I) / slip is held to 130 1/s."""
    made = MADE["10 inch"]
    height = 0.227 - made.body.center[2]
    lever = made.body.mass * height**2 / np.min(np.diag(made.body.inertia)[:2])
    slip = contents(made, "X")["landing_gear"]["slip_speed"]
    assert slip == pytest.approx(9.80665 * (1.0 + lever) / 130.0, rel=2e-3)


def _surface(solid) -> np.ndarray:
    """Points of a part, corners and edges included."""
    if solid.kind == "blades":
        turn = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        r = solid.size[0]
        return np.array(solid.position) + np.stack(
            [r * np.cos(turn), r * np.sin(turn), 0 * turn], axis=1
        )
    ends = np.linspace(-1.0, 1.0, 9)
    grid = np.stack(np.meshgrid(ends, ends, ends), axis=-1).reshape(-1, 3)
    if solid.kind == "box":
        return np.array(solid.position) + grid * np.array(solid.size) / 2 @ (
            solid.rotation.T
        )
    length, outer, _ = solid.size
    grid = grid[np.hypot(grid[:, 1], grid[:, 2]) <= 1.0]
    lying = grid * [length / 2, outer, outer]
    if solid.upright:
        lying = lying[:, [1, 2, 0]]
    return np.array(solid.position) + lying @ solid.rotation.T


@pytest.mark.parametrize("name", MADE)
def test_every_part_is_inside_the_hitbox(name):
    made = MADE[name]
    hitbox = through_the_file(made).profile.hitbox
    for solid in made.solids:
        if solid.name.startswith(("Joint", "Mount")):
            continue  # weights, not parts: nobody sees them
        points = _surface(solid) - made.body.center
        gaps = np.linalg.norm(points[:, None] - hitbox.centers, axis=2) - hitbox.radii
        assert np.max(np.min(gaps, axis=1)) < 1e-5, solid.name
    # And not a balloon: it reaches little past the propellers' tips.
    tips = made.frame.wheelbase / 2 + made.power.pair.diameter / 2
    assert hitbox.reach < 1.15 * max(tips, made.ground)


# ---- what is wrong -----------------------------------------------------------------


@pytest.mark.parametrize(
    "change, says",
    [
        (dict(pair="mn3508_kv380_p14x48"), "propellers: 14 in, and the frame takes"),
        (dict(battery="tattu_6000_6s"), "battery: 6S, and the motor is made for 3S"),
        (dict(battery_place=Place("bottom", 0.08)), "off the plate"),
        (dict(battery_place=Place("bottom", 0.0, 0.07)), "a leg is in its place"),
        (
            dict(loads=(Load("own", Place("bottom"), mass=0.1),)),
            "it is in the same place as",
        ),
        (dict(loads=(Load("own", Place("top"), mass=2.5),)), "weight: its thrust is"),
        (
            dict(loads=(Load("own", Place("top"), size=(0.4, 0.4, 0.05)),)),
            "a propeller would hit it",
        ),
        (
            dict(
                battery_place=Place("top"),
                loads=(Load("own", Place("bottom"), size=(0.05, 0.05, 0.25)),),
            ),
            "it would rest on the floor",
        ),
        (
            dict(loads=(Load("own", Place("top", 0.07), mass=1.3),)),
            "balance: a motor needs",
        ),
    ],
)
def test_what_is_wrong_is_said(change, says):
    problems = assemble(replace(X500, **change)).problems
    assert any(says in p for p in problems), problems


def test_currents_that_are_too_much():
    """The 7 inch on a pack of 1.3 A h rated 160C is fine; on the 25C one, not."""
    seven = RECIPES["7 inch"]
    said = assemble(replace(seven, battery="tattu_4500_6s")).problems
    assert any("A at full throttle, and it gives 112 A" in p for p in said)
    assert not any("motors:" in p for p in said)


def test_nothing_is_said_of_parts_that_only_touch():
    beside = Load("own", Place("top", 0.0, 0.0395 + 0.02), size=(0.06, 0.04, 0.03))
    made = assemble(replace(X500, loads=(*X500.loads, beside)))
    assert made.problems == ()


def test_a_heavy_drone_that_is_balanced_is_only_heavy():
    """At 1.6 times its weight every motor hovers at 62 %: nothing to move."""
    carried = 4 * MADE["10 inch"].params.max_rotor_thrust / GRAVITY / 1.6
    load = Load("own", Place("top"), mass=carried - 1.5777)
    made = assemble(replace(X500, loads=(load,)))
    assert made.thrust_to_weight == pytest.approx(1.6, rel=1e-3)
    assert made.problems == ()


def test_a_thin_load_fits_under_the_propellers():
    """They turn 42 mm over the plates' middle, less half a disc; the shelf is at
    15 mm: 10 mm of load leave 13."""
    thin = Load("own", Place("top"), size=(0.4, 0.4, 0.010))
    tall = Load("own", Place("top"), size=(0.4, 0.4, 0.020))
    said = assemble(replace(X500, loads=(thin,))).problems
    assert not any("propeller" in p for p in said), said
    assert any(
        "propeller" in p for p in assemble(replace(X500, loads=(tall,))).problems
    )


@pytest.mark.parametrize("name", MADE)
def test_the_teacher_flies_every_size(name):
    """What the gains are for: nobody tuned these drones, and of 24 drawn from each
    one's ranges the automatic teacher takes 20 at least round the first course."""
    drone = through_the_file(MADE[name], name)
    env = CourseEnv(
        load_course(ROOT / "courses" / "first_course.yaml"),
        n=24,
        realism=teacher_lab(drone),
        profile=drone.profile,
        stop=StopAfterFinish(),
    )
    laps = fly(AutoTeacher(env), env, seed=MEASURE_SEED)
    assert np.sum(np.array(laps["status"]) == 1) >= 20
