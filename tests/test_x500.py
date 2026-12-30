"""The Holybro X500 (drones/x500.yaml, phase 15), a drone written only as a
file: its numbers against PX4's Gazebo model by hand (the mass and inertia of
body and rotors about their common centre of mass, the parallel-axis terms
written out), its collision boxes inside its hitbox, its rotors as PX4's
airframes allocate them, its rate loop the real X500 V2's; and it flies with
Jineta's loops (the Iris's gains carry over): it stands on its skids without
sliding, takes off and holds a hover."""

from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.control import Autopilot
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.profiles import IRIS_GAINS
from jineta.jinete.px4 import hover_thrust
from jineta.jinete.stability import jacobian
from jineta.picadero.drone import load_drone
from jineta.picadero.px4_parameters import check_geometry, notes, rate_loop

ROOT = Path(__file__).resolve().parent.parent
X500 = load_drone(ROOT / "drones" / "x500.yaml")

# PX4-gazebo-models (main at e5997f4) models/x500_base/model.sdf, FLU from
# base_link's origin.
BASE_MASS = 2.0
BASE_INERTIA = np.diag([0.02166666666666667, 0.02166666666666667, 0.04000000000000001])
ROTOR_MASS = 0.016076923076923075
ROTOR_INERTIA = np.array(
    [3.8464910483993325e-07, 2.6115851691700804e-05, 2.649858234714004e-05]
)
ROTOR_HUBS = np.array(
    [
        [0.174, -0.174, 0.06],
        [-0.174, 0.174, 0.06],
        [0.174, 0.174, 0.06],
        [-0.174, -0.174, 0.06],
    ]
)
# (size, centre, roll [rad]) of each collision box of base_link and a rotor.
COLLISIONS = [
    ([0.35355339059327373, 0.35355339059327373, 0.05], [0.0, 0.0, 0.007], 0.0),
    ([0.015, 0.015, 0.21], [0.0, -0.098, -0.123], -0.35),
    ([0.015, 0.015, 0.21], [0.0, 0.098, -0.123], 0.35),
    ([0.25, 0.015, 0.015], [0.0, -0.132, -0.2195], 0.0),
    ([0.25, 0.015, 0.015], [0.0, 0.132, -0.2195], 0.0),
]
ROTOR_BOX = [0.2792307692307692, 0.016923076923076923, 0.0008461538461538462]

# PX4's airframes (PX4-Autopilot main at 1453571): 4001_gz_x500 (the
# Gazebo model's) and 4019_x500_v2 (the real drone's), as they set them.
GZ_AIRFRAME = {
    "CA_ROTOR_COUNT": 4,
    "CA_ROTOR0_PX": 0.174, "CA_ROTOR0_PY": 0.174, "CA_ROTOR0_KM": 0.05,
    "CA_ROTOR1_PX": -0.174, "CA_ROTOR1_PY": -0.174, "CA_ROTOR1_KM": 0.05,
    "CA_ROTOR2_PX": 0.174, "CA_ROTOR2_PY": -0.174, "CA_ROTOR2_KM": -0.05,
    "CA_ROTOR3_PX": -0.174, "CA_ROTOR3_PY": 0.174, "CA_ROTOR3_KM": -0.05,
    "MPC_THR_HOVER": 0.6,
}  # fmt: skip
REAL_AIRFRAME = {
    "IMU_GYRO_CUTOFF": 30, "MC_ROLLRATE_P": 0.14, "MC_PITCHRATE_P": 0.14,
    "MC_ROLLRATE_I": 0.3, "MC_PITCHRATE_I": 0.3, "MC_ROLLRATE_D": 0.004,
    "MC_PITCHRATE_D": 0.004, "CA_ROTOR_COUNT": 4,
    "CA_ROTOR0_PX": 1, "CA_ROTOR0_PY": 1, "CA_ROTOR1_PX": -1, "CA_ROTOR1_PY": -1,
    "CA_ROTOR2_PX": 1, "CA_ROTOR2_PY": -1, "CA_ROTOR2_KM": -0.05,
    "CA_ROTOR3_PX": -1, "CA_ROTOR3_PY": 1, "CA_ROTOR3_KM": -0.05,
}  # fmt: skip


def flu_to_frd(points: np.ndarray) -> np.ndarray:
    return np.asarray(points) * [1.0, -1.0, -1.0]


def center_of_mass() -> np.ndarray:
    """Of body and rotors together, FLU from base_link's origin."""
    total = BASE_MASS + 4 * ROTOR_MASS
    return ROTOR_MASS * ROTOR_HUBS.sum(axis=0) / total


def test_mass_and_inertia_of_body_and_rotors_by_hand():
    params = X500.profile.params
    assert params.mass == pytest.approx(BASE_MASS + 4 * ROTOR_MASS, abs=1e-4)
    com = center_of_mass()
    assert com == pytest.approx([0.0, 0.0, 0.00187], abs=1e-5)
    # About the common centre: each part's own inertia + m (|d|^2 I - d d^T);
    # a rotor's own, averaged over its spin in x and y.
    spin = np.diag([*[(ROTOR_INERTIA[0] + ROTOR_INERTIA[1]) / 2] * 2, ROTOR_INERTIA[2]])

    def shifted(mass, d):
        return mass * (d @ d * np.eye(3) - np.outer(d, d))

    inertia = BASE_INERTIA + shifted(BASE_MASS, -com)
    for hub in ROTOR_HUBS:
        inertia = inertia + spin + shifted(ROTOR_MASS, hub - com)
    # FLU to FRD flips two axes: a diagonal tensor stays as it is.
    np.testing.assert_allclose(params.inertia, inertia, atol=1e-6)
    assert inertia[0, 0] / BASE_INERTIA[0, 0] == pytest.approx(1.1027, abs=1e-4)


def test_rotors_from_the_centre_of_mass_and_the_motor_model():
    params = X500.profile.params
    hubs = flu_to_frd(ROTOR_HUBS - center_of_mass())
    for rotor, hub, spin in zip(params.rotors, hubs, (1, 1, -1, -1), strict=True):
        np.testing.assert_allclose(rotor.position, hub, atol=1e-5)
        assert rotor.spin == spin
    assert params.thrust_coefficient == 8.54858e-06
    assert params.max_rotor_speed == 1000.0
    assert params.moment_constant == 0.016
    assert params.propeller_radius == pytest.approx(ROTOR_BOX[0] / 2, abs=1e-5)
    # Thrust-to-weight 1.69, hover thrust 0.592.
    weight = params.mass * GRAVITY
    assert 4 * params.max_rotor_thrust / weight == pytest.approx(1.689, abs=1e-3)
    assert hover_thrust(params) == pytest.approx(0.592, abs=1e-3)


def box_corners(size, center, roll) -> np.ndarray:
    half = np.asarray(size) / 2
    corners = (
        np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
        * half
    )
    c, s = np.cos(roll), np.sin(roll)
    rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return corners @ rotation.T + center


def test_every_collision_box_of_the_model_is_inside_the_hitbox():
    hitbox = X500.profile.hitbox
    com = np.array([0.0, 0.0, 0.00187])  # the file's (cells touch their corners)
    for size, center, roll in COLLISIONS:
        corners = flu_to_frd(box_corners(size, center, roll) - com)
        assert np.all(hitbox.contains(corners)), (size, center)
    # A blade swept round its hub: its tip at every heading.
    for hub in ROTOR_HUBS:
        for heading in np.linspace(0.0, 2 * np.pi, 24, endpoint=False):
            tip = hub + ROTOR_BOX[0] / 2 * np.array(
                [np.cos(heading), np.sin(heading), 0]
            )
            assert hitbox.contains(flu_to_frd(tip - com)[None])[0]


def test_its_skids_stand_on_the_floor():
    gear, params = X500.profile.gear, X500.profile.params
    bottom = -0.2195 - 0.015 / 2  # the skids' bottom, FLU
    np.testing.assert_allclose(
        gear.points[:, 2], center_of_mass()[2] - bottom, atol=1e-6
    )
    assert resting_height(gear, params.mass) == pytest.approx(0.22887 - 0.001, abs=1e-6)


def standing(params, gear) -> tuple[Multirotor, np.ndarray]:
    """A drone at rest on the floor, its rotors stopped."""
    state = np.zeros(13)
    state[2], state[6] = -resting_height(gear, params.mass), 1.0
    return Multirotor(params, contact=GroundContact(gear)), state


def drawn(drone):
    """The drones at the ends of the ranges of what decides how one stands."""
    params, ranges = drone.profile.params, drone.ranges
    for mass, inertia in product(ranges.mass, ranges.inertia):
        yield replace(params, mass=mass * params.mass, inertia=inertia * params.inertia)


@pytest.mark.parametrize("name", ["x500", "iris"])
def test_no_drawn_drone_slides_on_the_floor(name):
    """Every way of rocking or sliding dies out in RK4 at 100 Hz: what a step
    multiplies a mode of rate lambda by, 1 + z + z^2/2 + z^3/6 + z^4/24 with
    z = lambda dt, stays under 1. With the slip speed at 0.2 m/s the X500's sideways
    creep grew 3.3 times a step; at 0.3 it still did for its lightest inertia."""
    drone = load_drone(ROOT / "drones" / f"{name}.yaml")
    for params in (drone.profile.params, *drawn(drone)):
        vehicle, still = standing(params, drone.profile.gear)
        modes = np.linalg.eigvals(
            jacobian(lambda y, v=vehicle: v.derivative(0.0, y), still)
        )
        z = modes * 0.01
        grows = np.abs(1.0 + z + z**2 / 2 + z**3 / 6 + z**4 / 24)
        assert np.all(grows[np.abs(modes) > 1e-6] < 0.95), name


def test_a_nudge_dies_out():
    """The same seen in flight time: pushed sideways and forward at 1 mm/s, the X500
    that slides worst (the least inertia) is at rest in a second."""
    lightest = min(drawn(X500), key=lambda p: p.inertia[0, 0] / p.mass)
    vehicle, state = standing(lightest, X500.profile.gear)
    state[3:5] = 1e-3
    _, states = run(vehicle.derivative, state, 0.01, 1.0, post_step=normalize_attitude)
    assert np.max(np.abs(states[-1][3:6])) < 1e-6
    assert np.max(np.abs(states[-1][:2])) < 1e-3


def test_its_slip_speed_is_the_hangars_rule():
    """mu g (1 + m h^2 / I) / slip = 130 1/s, rounded up."""
    params, gear = X500.profile.params, X500.profile.gear
    height = gear.points[0, 2]
    lever = params.mass * height**2 / params.inertia[0, 0]
    slip = gear.friction * GRAVITY * (1.0 + lever) / 130.0
    assert slip == pytest.approx(0.417, abs=1e-3)
    assert slip < gear.slip_speed < 1.02 * slip


def test_px4s_airframes_allocate_the_same_frame():
    """The Gazebo airframe gives the rotors in metres, the real X500 V2's as a
    +-1 square: PX4 normalises its mix, so both are the profile's frame. PX4's
    moment constant (0.05) is not the model's (0.016): noted, not refused."""
    params = X500.profile.params
    check_geometry(GZ_AIRFRAME, params)
    check_geometry(REAL_AIRFRAME, params)
    found = notes(GZ_AIRFRAME, params)
    assert len(found) == 1 and "moment constants" in found[0]  # 0.6 vs 0.592: fine


def test_its_rate_loop_is_the_real_x500s():
    assert X500.px4 == rate_loop(REAL_AIRFRAME)
    assert X500.px4.p == (0.14, 0.14, 0.2) and X500.px4.gyro_cutoff == 30.0
    assert X500.profile.gains is IRIS_GAINS
    assert "4019_x500_v2" in X500.sources["px4"]
    assert "e5997f4" in X500.sources["vehicle"]


def test_it_takes_off_and_hovers_with_jinetas_loops():
    params, gains, gear, _ = X500.profile
    vehicle = Multirotor(params, contact=GroundContact(gear))
    autopilot = Autopilot(vehicle, gains, 0.01, landed=True)

    def pre_step(t, y):
        up = -1.0 if t < 1.5 else 0.0  # 1 m/s up for 1.5 s, then hold
        autopilot.velocity_command = np.array([0.0, 0.0, up])
        autopilot(t, y)

    start = np.zeros(13)
    start[6] = 1.0
    start[2] = -resting_height(gear, params.mass)
    _, states = run(
        vehicle.derivative, start, 0.01, 6.0, pre_step=pre_step,
        post_step=normalize_attitude,
    )  # fmt: skip
    end = states[-1]
    assert not autopilot.landed
    assert -end[2] == pytest.approx(0.228 + 1.5, abs=0.15)
    assert np.linalg.norm(end[3:6]) < 0.05
    assert np.linalg.norm(end[7:10]) < 1e-3  # level
