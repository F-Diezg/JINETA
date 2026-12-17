"""Which drawn drones a policy fails (examples.sensitivity, loose end 46): the
drones it reads are the ones an environment draws, the thirds split them
evenly, and the narrowed ranges (randomization.NARROWED) hold the
thrust-to-weight ratio where measured policies fly."""

import dataclasses

import numpy as np
import pytest

from examples.sensitivity import drawn_drones, success_by_thirds
from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.jinete.profiles import IRIS
from jineta.picadero.env import CourseEnv
from jineta.picadero.randomization import NARROWED, Randomization
from jineta.picadero.realism import RANDOMISED_LAB, RANDOMISED_PX4_LAB
from jineta.picadero.training import realism_from_label, realism_label
from tests.test_env import COURSE_FILE

COURSE = load_course(COURSE_FILE)


@pytest.mark.parametrize("realism", [RANDOMISED_LAB, RANDOMISED_PX4_LAB])
def test_the_drones_read_are_the_environments(realism):
    env = CourseEnv(COURSE, n=40, realism=realism)
    env.reset(seed=21)
    drones = drawn_drones(realism, 21, 40)
    np.testing.assert_allclose(drones["mass"] * IRIS.mass, env.vehicles.body.mass)
    speed = env.vehicles.max_rotor_speed[:, 0]
    np.testing.assert_allclose(drones["max rotor speed"] * IRIS.max_rotor_speed, speed)
    np.testing.assert_allclose(
        drones["latency [ms]"] / 1000.0, env.delays * env.dt, atol=env.dt / 2
    )
    thrust = 4 * env.vehicles.thrust_coefficient[:, 0] * speed**2
    np.testing.assert_allclose(
        drones["thrust / weight"], thrust / (env.vehicles.body.mass * GRAVITY)
    )
    if realism.autopilot is not None:
        np.testing.assert_array_equal(
            drones["rate loop K"], env.pilot.rate_loop.k_factor
        )
    else:
        assert "rate loop K" not in drones


def test_the_thirds_split_the_drones_and_give_each_ones_share():
    values = np.arange(300.0)
    finished = values >= 150  # half the middle third, all the top one
    edges, shares = success_by_thirds(values, finished)
    assert edges[0] == 0.0 and edges[-1] == 299.0
    np.testing.assert_allclose(shares, [0.0, 0.5, 1.0])


def test_a_realism_without_draws_is_refused():
    with pytest.raises(ValueError):
        drawn_drones(dataclasses.replace(RANDOMISED_LAB, randomization=None), 0, 4)


def test_the_narrowed_ranges_and_their_thrust_to_weight():
    """Mass and thrust within 5 %, the battery above 0.9, latency 5-30 ms;
    the rest as phase 12. The thrust-to-weight ratio's extremes by hand:
    1.896 x 0.95 x 0.9^2 / 1.05 = 1.39 and 1.896 x 1.05 / 0.95 = 2.10."""
    wide = Randomization()
    assert NARROWED.mass == (0.95, 1.05)
    assert NARROWED.thrust_coefficient == (0.95, 1.05)
    assert NARROWED.max_rotor_speed == (0.9, 1.0)
    assert NARROWED.latency == (0.005, 0.03)
    for name in ("inertia", "moment_constant", "rotor_drag", "body_drag"):
        assert getattr(NARROWED, name) == getattr(wide, name)
    assert NARROWED.motor_time_constant == wide.motor_time_constant
    assert NARROWED.rate_loop == wide.rate_loop
    profile = 4 * IRIS.thrust_coefficient * IRIS.max_rotor_speed**2
    profile /= IRIS.mass * GRAVITY
    assert profile == pytest.approx(1.896, abs=1e-3)
    ratio = drawn_drones(RANDOMISED_PX4_LAB, 0, 50000)["thrust / weight"]
    assert ratio.min() >= profile * 0.95 * 0.81 / 1.05 - 1e-12
    assert ratio.max() <= profile * 1.05 / 0.95 + 1e-12
    assert ratio.min() == pytest.approx(1.39, abs=0.02)  # the corner is rare
    assert ratio.max() == pytest.approx(2.10, abs=0.02)
    assert RANDOMISED_PX4_LAB.randomization == NARROWED
    assert RANDOMISED_LAB.randomization == wide


def test_the_label_tells_the_ranges_apart():
    narrowed_lab = dataclasses.replace(RANDOMISED_LAB, randomization=NARROWED)
    for realism in (RANDOMISED_LAB, RANDOMISED_PX4_LAB, narrowed_lab):
        assert realism_from_label(realism_label(realism)) == realism
    assert "narrowed" in realism_label(RANDOMISED_PX4_LAB)
    assert "narrowed" not in realism_label(RANDOMISED_LAB)
    custom = dataclasses.replace(
        RANDOMISED_LAB, randomization=Randomization(mass=(0.5, 1.5))
    )
    assert "custom" in realism_label(custom)
