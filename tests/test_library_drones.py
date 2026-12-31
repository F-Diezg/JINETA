"""The library's new drones (phase 23), each against what its maker or its authors
measured and the file does not repeat: the Crazyflie's bench and its largest load, the
speed at which the HoverGames hovers, the TII racer's weight and its motors' bench, the
X500 V2's kit; and each stands still on the floor, takes off and holds a hover."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.core.environment import GRAVITY
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.guarnes import powertrain
from jineta.guarnes.build import assemble, contents
from jineta.guarnes.catalog import catalog
from jineta.guarnes.tuning import GAIN_MARGIN, PHASE_MARGIN, design, margins, max_tilt
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.control import Autopilot
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.stability import jacobian
from jineta.picadero.drone import load_drone
from taller.library import size, thrust_to_weight
from tests.test_x500 import drawn, standing

ROOT = Path(__file__).resolve().parents[1]
RPM = np.pi / 30.0
NEW = ("crazyflie", "tii_racer", "x500_v2", "hovergames")
DRONES = {name: load_drone(ROOT / "drones" / f"{name}.yaml") for name in NEW}

# Bitcraze's "PWM to thrust": thrust of the whole drone [g] and mean speed [rpm].
CRAZYFLIE_BENCH = [
    (1.6, 4485), (4.8, 7570), (7.9, 9374), (10.9, 10885), (13.9, 12277),
    (17.3, 13522), (21.0, 14691), (24.4, 15924), (28.6, 17174), (32.8, 18179),
    (37.3, 19397), (41.7, 20539), (46.0, 21692), (51.9, 22598), (57.9, 23882),
]  # fmt: skip


def params(name):
    return DRONES[name].profile.params


# ---- the Crazyflie -------------------------------------------------------------------


def test_the_crazyflie_lifts_what_its_bench_says():
    """Within 5 % from 17 g up, and 8 % from half its weight, which is where it flies;
    its slowest rows lift less than the model says, by 5 to 20 %."""
    p = params("crazyflie")
    grams, rpm = np.array(CRAZYFLIE_BENCH).T
    ours = 4 * p.thrust_coefficient * (rpm * RPM) ** 2 / GRAVITY * 1e3
    flown = grams > 13.5
    np.testing.assert_allclose(ours[flown], grams[flown], rtol=0.08)
    np.testing.assert_allclose(ours[grams > 17], grams[grams > 17], rtol=0.05)
    assert np.all(ours[~flown] > grams[~flown])
    assert p.max_rotor_speed == pytest.approx(23882 * RPM, rel=1e-5)
    # The 57.9 g of that row, for 27 g.
    assert thrust_to_weight(DRONES["crazyflie"]) == pytest.approx(57.9 / 27, rel=0.03)


def test_the_crazyflie_lifts_the_load_its_maker_allows():
    """15 g more (Bitcraze's data sheet), with some thrust left to steer; with the
    thrust coefficient of Bitcraze's own model it could not take off with it."""
    p = params("crazyflie")
    heavy = (p.mass + 0.015) * GRAVITY
    assert 4 * p.max_rotor_thrust > 1.3 * heavy
    assert 4 * 1.28192e-8 * 2618.0**2 < heavy


def test_the_crazyflie_is_the_size_of_its_data_sheet():
    """92 x 92 x 29 mm between motors and with their mounts: its motors within that."""
    assert 0.08 < size(DRONES["crazyflie"]) < 0.092
    boxes = yaml.safe_load((ROOT / "drones/crazyflie.yaml").read_text("utf-8"))
    (box,) = boxes["hitbox"]["boxes"]
    assert box["size"][2] == 0.029
    feet = DRONES["crazyflie"].profile.gear.points[:, 2]
    np.testing.assert_allclose(box["center"][2] + 0.029 / 2, feet)


# ---- the HoverGames ------------------------------------------------------------------


def test_the_hovergames_hovers_at_the_speed_it_was_seen_to():
    """The thesis reads about 5900 rpm in a hover (section 6.3.1), apart from the thrust
    constant it fits."""
    p = params("hovergames")
    speed = np.sqrt(p.mass * GRAVITY / 4 / p.thrust_coefficient) / RPM
    assert speed == pytest.approx(5900, rel=0.01)
    assert p.max_rotor_speed == pytest.approx(10000 * RPM, rel=1e-4)


def test_the_hovergames_is_half_a_metre_across():
    """25 cm from the middle to each rotor; 2243 g = 1808 + 395 of battery + 4 x 10."""
    assert size(DRONES["hovergames"]) == pytest.approx(0.5, abs=1e-5)
    assert params("hovergames").mass == pytest.approx(1.808 + 0.395 + 4 * 0.010)


# ---- the hangar's two ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["tii_racer", "x500_v2"])
def test_a_file_from_the_hangar_is_its_parts(name):
    """The file is what the hangar writes today of the recipe in it."""
    data = yaml.safe_load((ROOT / "drones" / f"{name}.yaml").read_text("utf-8"))
    made = assemble(DRONES[name].build)
    assert made.problems == () and made.notes == ()
    again = yaml.safe_load(
        yaml.safe_dump(contents(made, data["name"]), sort_keys=False)
    )

    def numbers(value):
        """Every number in it, in order: the last digits differ between computers."""
        if isinstance(value, dict | list):
            inside = value.values() if isinstance(value, dict) else value
            return [n for v in inside for n in numbers(v)]
        return [value] if isinstance(value, int | float) else []

    for section in ("vehicle", "landing_gear", "hitbox", "gains", "px4"):
        assert again[section].keys() == data[section].keys()
        ours, theirs = numbers(again[section]), numbers(data[section])
        assert len(theirs) > 2
        assert ours == pytest.approx(theirs, rel=1e-4, abs=1e-9), section
    assert again["build"] == data["build"]


def test_the_racer_is_agile_and_no_stronger_than_the_real_one():
    """870 g with its battery, 215 mm, and between 5 and 10 times its weight of thrust
    (loose end 9): under the 7.5 its makers read on a load cell, since the hangar's
    battery sags more; the bench's thrust alone, with no sag, would be 9.3."""
    drone = DRONES["tii_racer"]
    assert params("tii_racer").mass == pytest.approx(0.870, abs=1e-5)
    assert size(drone) == pytest.approx(0.215, abs=1e-5)
    assert 5.0 < thrust_to_weight(drone) < 7.5
    assert 4 * 2025.5 / 870 == pytest.approx(9.31, abs=0.01)


def test_the_racers_motor_goes_through_its_bench():
    """T-Motor's rows of the F60 PRO V KV2020 with the T5147: the thrust within 5 %, but
    at a fifth of the throttle (12 %), and full throttle by construction."""
    pair = catalog().pairs["f60prov_kv2020_t5147"].pair
    for row in pair.bench:
        ours = pair.thrust_coefficient * (row.rpm * RPM) ** 2 / powertrain.GRAM
        allowed = 0.13 if row.throttle < 0.3 else 0.05
        assert ours == pytest.approx(row.grams, rel=allowed)
    assert pair.speed(pair.full.volts) == pytest.approx(pair.full.rpm * RPM, rel=1e-6)
    # Nothing flown comes from the winding, which nobody publishes.
    assert pair.working_resistance > 2 * pair.winding


def test_the_racers_battery_hangs_in_its_cage():
    """The cage is 46 mm high under the lower plate and holds the battery, 42 mm; the
    drone stands on its four corners and weighs it."""
    made = assemble(DRONES["tii_racer"].build)
    part = {s.name: s for s in made.solids}
    cage, battery = part["Battery cage"], part["Tattu R-Line V5 6S 1400 mAh"]
    plate = part["Bottom plate"]
    under = plate.position[2] + plate.half[2]
    assert cage.position[2] - cage.half[2] == pytest.approx(under)
    assert made.ground == pytest.approx(under + 0.046)
    assert battery.position[2] + battery.half[2] < made.ground
    assert np.all(battery.half < cage.half) and cage.mass == 0.039
    feet = DRONES["tii_racer"].profile.gear.points
    np.testing.assert_allclose(np.abs(feet[:, 0]), 0.083 / 2, atol=1e-5)
    np.testing.assert_allclose(np.abs(feet[:, 1]), 0.0535 / 2, atol=1e-5)
    # It can touch a gate's frame: its corners are in the hitbox.
    corners = cage.half * np.array([[x, y, 1] for x in (-1, 1) for y in (-1, 1)])
    at = np.array(cage.position) + corners * 0.999 - made.body.center
    assert np.all(DRONES["tii_racer"].profile.hitbox.contains(at))


def test_the_x500_v2_is_the_kit_with_nothing_on_board():
    """The hangar's 10 inch less its computer: 1752 - 174 g."""
    p = params("x500_v2")
    assert p.mass == pytest.approx(1.7517 - 0.174, abs=1e-4)
    assert size(DRONES["x500_v2"]) == pytest.approx(0.5, abs=1e-5)


# ---- all of them ---------------------------------------------------------------------


@pytest.mark.parametrize("name", NEW)
def test_its_loops_are_the_hangars_design(name):
    drone, p = DRONES[name], params(name)
    assert drone.px4 == design(p)
    roll = margins(p, drone.px4)
    assert roll.gain >= GAIN_MARGIN and roll.phase >= PHASE_MARGIN
    lean = np.degrees(drone.profile.gains.velocity.max_tilt)
    assert lean == pytest.approx(max_tilt(roll.crossover))


@pytest.mark.parametrize("name", NEW)
def test_no_drawn_one_slides_on_the_floor(name):
    """As the X500 and the Iris (tests/test_x500.py): every mode dies out in RK4."""
    drone = DRONES[name]
    for p in (drone.profile.params, *drawn(drone)):
        vehicle, still = standing(p, drone.profile.gear)
        modes = np.linalg.eigvals(
            jacobian(lambda y, v=vehicle: v.derivative(0.0, y), still)
        )
        z = modes * 0.01
        grows = np.abs(1.0 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
        assert np.all(grows[np.abs(modes) > 1e-6] < 0.97)


@pytest.mark.parametrize("name", NEW)
def test_it_takes_off_and_hovers(name):
    """1 m/s up for 1.5 s with Jineta's loops and its motors' lag, then held: 1.5 m
    higher, level and still, each rotor with a quarter of the weight."""
    p, gains, gear, _ = DRONES[name].profile
    vehicle = Multirotor(p, contact=GroundContact(gear), motor_lag=True)
    autopilot = Autopilot(vehicle, gains, 0.01, landed=True)

    def pre_step(t, y):
        autopilot.velocity_command = np.array([0.0, 0.0, -1.0 if t < 1.5 else 0.0])
        autopilot(t, y)

    start = np.zeros(13)
    start[2], start[6] = -resting_height(gear, p.mass), 1.0
    start = vehicle.initial_state(start)
    _, states = run(
        vehicle.derivative, start, 0.01, 7.0, pre_step=pre_step,
        post_step=normalize_attitude,
    )  # fmt: skip
    end = states[-1]
    assert start[2] - end[2] == pytest.approx(1.5, abs=0.15)
    assert np.linalg.norm(end[3:6]) < 0.05 and np.linalg.norm(end[7:10]) < 0.01
    thrust = p.thrust_coefficient * np.sum(end[13:] ** 2)
    assert thrust == pytest.approx(p.mass * GRAVITY, rel=0.02)
