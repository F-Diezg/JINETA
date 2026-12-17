"""The observation outside the environment (riendas.observation): one drone's
row built from its state, next gate and previous action is the environment's
row, bit for bit, over whole episodes (ideal, with sensors, with the finish
flag, with the nearest surfaces); an observer that does not fit the agent is
refused."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.picadero.courses import random_course
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.realism import LAB
from riendas.observation import observe, observer_for

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
PHASE_11 = Agent.load(ROOT / "policies" / "first_course.npz")


def fly_and_compare(env: CourseEnv, agent: Agent, steps: int, use_estimate=False):
    """Fly the environment with the agent's mean action and check, after every
    step, that each drone's row is `observe` of its state (or estimate), next
    gate and previous action. Returns the statuses seen."""
    observer = observer_for(env.course, agent)
    observations, _ = env.reset(seed=3)
    seen = set()
    for _ in range(steps):
        states = env.estimator.estimate if use_estimate else env.flight.states
        for i in range(env.n):
            row = observe(
                observer,
                states[i],
                int(env.flight.referee.next_gate[i]),
                env.previous_action[i],
            )
            assert row.dtype == np.float32
            np.testing.assert_array_equal(row, observations[i])
        observations, _, _, _, info = env.step(agent.act(observations))
        seen.update(int(s) for s in info["status"])
    return seen


def test_ideal_episodes_bit_for_bit():
    # Phase 11's policy finishes its lap (3.23 s, ~162 steps) and restarts.
    env = CourseEnv(COURSE, n=2)
    seen = fly_and_compare(env, PHASE_11, 200)
    assert 1 in seen  # FINISHED: the restart was crossed too


def test_with_sensors_from_the_estimate():
    env = CourseEnv(COURSE, n=2, realism=LAB)
    fly_and_compare(env, PHASE_11, 120, use_estimate=True)


def test_with_the_finish_flag():
    agent = PHASE_11.widened(1)
    agent.info = {**PHASE_11.info, "stop": True}
    env = CourseEnv(COURSE, n=1, stop=StopAfterFinish())
    observer = observer_for(COURSE, agent)
    assert observer.finish_flag
    fly_and_compare(env, agent, 200)
    # After the last gate the flag is 1.
    row = observe(observer, env.flight.states[0], -1, np.zeros(4))
    assert row[-1] == 1.0


def test_with_the_nearest_surfaces_on_a_random_course():
    course = random_course(np.random.default_rng(7))
    env = CourseEnv(course, n=3, nearest=4)
    agent = Agent.create(
        env.observation_space.shape[0], 4, (16,), np.random.default_rng(0)
    )
    agent.info = {"course": "random", "nearest": 4}
    fly_and_compare(env, agent, 60)


def test_an_agent_that_does_not_fit_is_refused():
    with pytest.raises(ValueError, match="sees 43 numbers"):
        observer_for(COURSE, PHASE_11, lookahead=3)
    other = dataclasses.replace(COURSE, name="Another course")
    with pytest.raises(ValueError, match="trained on 'First course'"):
        observer_for(other, PHASE_11)
    nearer = Agent.load(ROOT / "policies" / "first_course.npz")
    nearer.info = {**nearer.info, "nearest": 4}
    with pytest.raises(ValueError, match="sees 43 numbers"):
        observer_for(COURSE, nearer)
