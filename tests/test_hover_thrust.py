"""The hover thrust in the observation (phase 20, step 1): what it is (a drone
whose rotors give it neither climbs nor sinks), drawn and measured per drone,
last in what the policy sees, kept in an agent's world, the same for `riendas`;
and nothing changed for whatever does not ask for it."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.escuadron.multirotor import BatchMultirotor
from jineta.jinete.px4 import hover_thrust
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv, hover_thrusts
from jineta.picadero.randomization import Randomization
from jineta.picadero.realism import RANDOMISED_PX4_LAB, Realism
from jineta.picadero.spaces import course_observer
from jineta.picadero.training import train
from jineta.picadero.world import (
    World,
    realism_for,
    realism_from_dict,
    realism_label,
    realism_to_dict,
    world_of,
)
from riendas.observation import observe, observer_for

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
X500 = load_drone(ROOT / "drones" / "x500.yaml")
LAB = realism_for(X500, RANDOMISED_PX4_LAB)


def seeing(error: float = 0.03, realism: Realism = LAB) -> Realism:
    return dataclasses.replace(realism, hover_thrust_error=error)


def environment(realism: Realism, n: int = 8, **kwargs) -> CourseEnv:
    return CourseEnv(COURSE, n=n, realism=realism, profile=X500.profile, **kwargs)


# ---- what it is -----------------------------------------------------------------


def test_a_drone_given_its_hover_thrust_neither_climbs_nor_sinks():
    """Every rotor at the relative thrust h turns at sqrt(h) of its maximum
    (thrust ~ speed^2): in still air at rest, each drawn drone's vertical
    acceleration is zero with its own h, and is not with the profile's."""
    params = X500.profile.params
    values, _ = Randomization().draw(params, np.random.default_rng(3), 32)
    h = hover_thrusts(params, values)
    drones = BatchMultirotor(params, 32)
    drones.set_parameters(np.arange(32), **values)
    states = np.zeros((32, 13))
    states[:, 2] = -5.0
    states[:, 6] = 1.0

    def vertical(relative):
        share = np.sqrt(np.broadcast_to(relative, (32,)))[:, None]
        drones.rotor_speed_command = share * drones.max_rotor_speed * np.ones((1, 4))
        return drones.derivative(0.0, states)[:, 5]

    np.testing.assert_allclose(vertical(h), 0.0, atol=1e-9)
    assert np.max(np.abs(vertical(hover_thrust(params)))) > 1.0


def test_the_profiles_own_numbers_give_the_profiles_hover_thrust():
    """The X500: 2.0643 kg on four rotors of 8.54858e-6 x 1000^2 N."""
    params = X500.profile.params
    by_hand = 2.0643 * 9.80665 / (4 * 8.54858e-6 * 1000.0**2)
    assert hover_thrust(params) == pytest.approx(by_hand, rel=1e-3)
    same = {k: np.array([getattr(params, k)]) for k in
            ("mass", "thrust_coefficient", "max_rotor_speed")}  # fmt: skip
    assert hover_thrusts(params, same)[0] == pytest.approx(hover_thrust(params))


# ---- drawn and measured ---------------------------------------------------------


def test_every_drone_is_measured_once_an_episode_with_its_error():
    env = environment(seeing(0.03), n=400)
    env.reset(seed=1)
    error = env.measured_hover_thrust / env.hover_thrust - 1.0
    assert np.max(np.abs(error)) <= 0.03
    # Uniform in +-3 %: a standard deviation of 3 % / sqrt(3), no bias.
    assert np.std(error) == pytest.approx(0.03 / np.sqrt(3.0), rel=0.1)
    assert abs(np.mean(error)) < 0.003
    before = env.measured_hover_thrust.copy(), env.hover_thrust.copy()
    env.step(np.zeros((400, 4)))
    np.testing.assert_array_equal(env.measured_hover_thrust, before[0])
    env._restart(np.arange(400) == 7)
    changed = env.measured_hover_thrust != before[0]
    assert list(np.flatnonzero(changed)) == [7]
    assert env.hover_thrust[7] != before[1][7]


def test_without_draws_it_is_the_profiles_exact():
    env = environment(Realism(hover_thrust_error=0.0), n=2)
    observations, _ = env.reset(seed=0)
    h = np.float32(hover_thrust(X500.profile.params))
    np.testing.assert_array_equal(observations[:, -1], [h, h])


def test_the_error_must_be_a_share():
    for wrong in (-0.01, 1.0, float("nan")):
        with pytest.raises(ValueError, match="hover_thrust_error"):
            Realism(hover_thrust_error=wrong)


# ---- in the observation -----------------------------------------------------------


def test_it_is_the_last_number_and_the_rest_is_as_before():
    """The drones drawn from a seed are the same with it and without it, and
    so is everything else they see at the start."""
    from jineta.picadero.finish import StopAfterFinish

    with_it = environment(seeing(), stop=StopAfterFinish())
    without = environment(LAB, stop=StopAfterFinish())
    a, _ = with_it.reset(seed=5)
    b, _ = without.reset(seed=5)
    assert a.shape[1] == b.shape[1] + 1 == with_it.observation_space.shape[0]
    np.testing.assert_array_equal(a[:, :-1], b)
    np.testing.assert_array_equal(
        a[:, -1], with_it.measured_hover_thrust.astype(np.float32)
    )
    np.testing.assert_array_equal(with_it.hover_thrust, without.hover_thrust)
    assert not np.array_equal(with_it.hover_thrust, with_it.measured_hover_thrust)


def test_an_observer_that_needs_it_refuses_to_guess():
    observer = course_observer(COURSE, hover_thrust=True)
    with pytest.raises(ValueError, match="hover thrust"):
        observer(np.eye(1, 13, 6), np.array([0]), np.zeros((1, 4)))


# ---- kept with the agent ----------------------------------------------------------


def test_a_realism_keeps_it_and_one_from_before_does_not_see_it():
    data = json.loads(json.dumps(realism_to_dict(seeing(0.02))))
    assert realism_from_dict(data) == seeing(0.02)
    del data["hover_thrust_error"]  # as written before phase 20
    assert realism_from_dict(data) == LAB
    assert realism_label(seeing()).endswith("hover thrust seen")
    assert "hover" not in realism_label(LAB)


def test_the_nominal_world_measures_it_exactly():
    nominal = World(COURSE, X500, seeing()).nominal().realism
    assert nominal.randomization is None and nominal.hover_thrust_error == 0.0
    assert World(COURSE, X500, LAB).nominal().realism.hover_thrust_error is None


def test_a_training_keeps_it_and_riendas_sees_what_the_environment_shows(tmp_path):
    settings = PPOSettings(rollout_steps=16, minibatch_size=64, epochs=1)
    short = dataclasses.replace(COURSE, time_limit=2.0)
    agent, _ = train(
        short, 16 * 8, tmp_path, n=8, settings=settings, evaluate_every=1,
        realism=seeing(), drone=X500, judged_by=4,
    )  # fmt: skip
    agent = Agent.load(tmp_path / "best.npz")
    assert agent.info["hover_thrust"]
    assert world_of(agent).realism == seeing()
    env = CourseEnv(short, n=1, realism=seeing(), profile=X500.profile)
    observer = observer_for(short, agent)
    shown, _ = env.reset(seed=2)
    for _ in range(5):
        mine = observe(
            observer, env.estimator.estimate[0], 0, env.previous_action[0],
            env.measured_hover_thrust[0],
        )  # fmt: skip
        np.testing.assert_array_equal(mine, shown[0])
        shown, *_ = env.step(agent.act(shown))


@pytest.mark.parametrize(
    "name",
    [
        "first_course",
        "px4_course",
        "teacher_iris_first",
        "teacher_x500_first",
        "teacher_x500_random",
    ],
)
def test_the_policies_of_before_see_what_they_saw(name):
    agent = Agent.load(ROOT / "policies" / f"{name}.npz")
    world = world_of(agent, None if "world" in agent.info else COURSE)
    assert world.realism.hover_thrust_error is None
    observer = observer_for(world.course, agent)
    assert not observer.hover_thrust
    env = CourseEnv(world.course, n=1, **world.env_kwargs())
    assert env.observation_space.shape == (agent.normalizer.size,)
