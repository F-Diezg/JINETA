"""The training environment over PX4's rate loop (phase 14b): an episode is
the reference engine's flight through `PX4RatePilot`, phase 11's policy does
not fly the course through it (as through PX4 in SITL), PX4's gyro reads the
sensors' noise, each drawn drone gets its own K, and the realism's label
names the loop."""

import dataclasses

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.doma.policy import Agent
from jineta.escuadron.control import BatchRatePilot
from jineta.escuadron.px4 import BatchPX4RatePilot
from jineta.escuadron.referee import STATUS_NAMES
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.profiles import IRIS, IRIS_HITBOX, IRIS_LANDING_GEAR
from jineta.jinete.px4 import PX4RateParams, PX4RatePilot
from jineta.picadero.env import CourseEnv
from jineta.picadero.randomization import NONE, Randomization
from jineta.picadero.realism import (
    IDEAL,
    LAB,
    PX4_LAB,
    RANDOMISED_LAB,
    RANDOMISED_PX4_LAB,
)
from jineta.picadero.training import fly
from jineta.picadero.world import realism_from_label, realism_label
from tests.test_env import COURSE, COURSE_FILE, DT, LIMITS, script

PX4 = PX4RateParams()
PX4_IDEAL = dataclasses.replace(IDEAL, autopilot=PX4)


def reference_episode(actions: np.ndarray) -> tuple[np.ndarray, str]:
    """The actions flown by the reference engine through PX4's loop
    (Multirotor on its gear, PX4RatePilot, the course's referee), each held
    for two steps until the lap ends: the states and how it ended."""
    vehicle = Multirotor(IRIS, contact=GroundContact(IRIS_LANDING_GEAR))
    pilot = PX4RatePilot(vehicle, PX4, DT, landed=True)
    referee = COURSE.referee(
        IRIS_HITBOX.centers, IRIS_HITBOX.radii, IRIS_LANDING_GEAR.points
    )
    thrust, rates = LIMITS.commands(actions)
    k = 0

    def pre_step(t, y):
        nonlocal k
        pilot.thrust_command, pilot.rate_command = thrust[k // 2], rates[k // 2]
        pilot(t, y)
        k += 1

    start = vehicle.initial_state(
        COURSE.start_state(resting_height(IRIS_LANDING_GEAR, IRIS.mass))
    )
    _, states = run(
        vehicle.derivative,
        start,
        DT,
        2 * len(actions) * DT,
        stop=referee,
        pre_step=pre_step,
        post_step=normalize_attitude,
    )
    return states, referee.status


@pytest.mark.parametrize("drone", [0, 3])
def test_an_episode_is_the_reference_engine_through_px4s_loop(drone):
    actions = script(drone, 400)
    states, status = reference_episode(actions)
    env = CourseEnv(COURSE, realism=PX4_IDEAL)
    assert isinstance(env.pilot, BatchPX4RatePilot)
    env.reset()
    for k, action in enumerate(actions):
        _, _, terminated, truncated, info = env.step(action[None])
        if terminated[0] or truncated[0]:
            break
        assert np.max(np.abs(env.flight.states[0] - states[2 * (k + 1)])) < 1e-9
    assert terminated[0]
    assert STATUS_NAMES[info["status"][0]] == status


def test_jinetas_loop_stays_the_default():
    assert isinstance(CourseEnv(COURSE).pilot, BatchRatePilot)
    assert isinstance(CourseEnv(COURSE, realism=LAB).pilot, BatchRatePilot)


def test_phase_11s_policy_does_not_fly_the_course_through_px4s_loop():
    """Trained over Jineta's faster loop, it finishes over it (3.235 s) and
    crosses no gate over PX4's, as it crossed none through PX4 in SITL (phase
    14, step 7; there it touched the floor, after pitching over on SIH's
    floor, which holds forces but not moments: loose end 56)."""
    course = load_course(COURSE_FILE)
    agent = Agent.load("policies/first_course.npz")
    nearest = int(agent.info.get("nearest", 0))
    jineta = fly(agent, CourseEnv(course, nearest=nearest))
    assert STATUS_NAMES[jineta["status"][0]] == "finished"
    px4 = fly(agent, CourseEnv(course, nearest=nearest, realism=PX4_IDEAL))
    assert STATUS_NAMES[px4["status"][0]] == "crashed"
    assert px4["gates"][0] == 0


def test_px4s_gyro_reads_the_sensors_noise_from_the_environments_draws():
    env = CourseEnv(COURSE, n=4, realism=PX4_LAB)
    noise = LAB.sensors.gyro_noise_density / np.sqrt(DT)
    assert env.pilot.gyro_noise == pytest.approx(noise)
    assert CourseEnv(COURSE, realism=PX4_IDEAL).pilot.gyro_noise == 0.0
    actions = np.tile([[0.3, 0.0, 0.0, 0.0]], (4, 1))

    def flown(seed: int) -> np.ndarray:
        env.reset(seed=seed)
        assert env.pilot.rng is env.np_random
        for _ in range(30):
            env.step(actions)
        return env.flight.states.copy()

    np.testing.assert_array_equal(flown(7), flown(7))
    assert not np.array_equal(flown(7), flown(8))


def test_each_drawn_drone_gets_its_own_k_within_the_range():
    env = CourseEnv(COURSE, n=200, realism=RANDOMISED_PX4_LAB)
    env.reset(seed=3)
    factors = env.pilot.rate_loop.k_factor
    low, high = Randomization().rate_loop
    assert np.all((factors >= low) & (factors <= high))
    assert len(np.unique(factors)) == 200
    # Uniform in the logarithm: as many slower loops as faster (uniform in
    # the factor itself would make 44 % slower).
    draws = Randomization().draw_rate_loop(np.random.default_rng(0), 20000)
    assert np.mean(draws < 1.0) == pytest.approx(0.5, abs=0.015)
    fixed = dataclasses.replace(RANDOMISED_PX4_LAB, randomization=NONE)
    env = CourseEnv(COURSE, n=5, realism=fixed)
    env.reset(seed=3)
    np.testing.assert_array_equal(env.pilot.rate_loop.k_factor, 1.0)


def test_jinetas_loop_draws_the_drones_of_phase_12():
    """Over Jineta's loop no K is drawn: the drones' numbers are those of
    `Randomization.draw` alone, as before phase 14b."""
    env = CourseEnv(COURSE, n=6, realism=RANDOMISED_LAB)
    env.reset(seed=11)
    rng = np.random.default_rng(11)
    values, latency = RANDOMISED_LAB.randomization.draw(IRIS, rng, 6)
    np.testing.assert_array_equal(env.vehicles.body.mass, values["mass"])
    np.testing.assert_array_equal(env.delays, np.round(latency / DT).astype(int))


def test_the_label_names_px4s_loop_and_gives_the_realism_back():
    for realism in (RANDOMISED_PX4_LAB, PX4_LAB, PX4_IDEAL, RANDOMISED_LAB, LAB):
        label = realism_label(realism)
        assert ("PX4 rate loop" in label) == (realism.autopilot is not None)
        assert realism_from_label(label) == realism
