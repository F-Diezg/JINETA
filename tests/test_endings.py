"""Tests for how laps end after the finish (phase 17, step 1): the
environment says which laps crossed the last gate and when; `fly` gives them
every gate and the last gate's time; `endings` counts the laps that crossed
the finish and then crashed or did not stop; the training's log, a drawn
evaluation, the recordings and the viewer's summaries and log keep them.

The cases are flown, not invented: the classical baseline flies on past the
first course's last gate into the wall 1.5 m behind it (a crash after the
finish, as test_finish shows against the reference engine); in the open hall
the braking follower stops (a finish) or, given 0.2 s, does not (a time-out
after the finish); held on the floor, a drone crosses nothing."""

import csv

import numpy as np
import pytest

from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.escuadron.referee import CRASHED, FINISHED, FLYING, TIMEOUT
from jineta.picadero.drone import IRIS_DRONE
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.recording import (
    Recording,
    crossed_finish,
    drone_shape,
    laps_from_flight,
)
from jineta.picadero.training import (
    LOG_COLUMNS,
    after_finish,
    endings,
    evaluate_drawn,
    fly,
    run_training,
)
from tests.test_env import COURSE
from tests.test_finish import OPEN, WEIGHTS, Braking, episode
from tests.test_training import BaselineAgent, ConstantAgent
from tribuna.run import Run, read_log
from tribuna.server import summary


def test_the_environment_says_which_laps_crossed_the_last_gate():
    # Without a stop rule: crossed is the finish, at the lap time.
    plain = CourseEnv(COURSE)
    *_, info, _ = episode(plain, BaselineAgent(plain))
    assert info["status"][0] == FINISHED and info["crossed"][0]
    assert info["crossing_time"][0] == info["lap_time"][0]
    # With it: the baseline crosses the same gate at the same moment and
    # crashes into the wall behind it; the lap is a crash that crossed.
    stopping = CourseEnv(COURSE, stop=StopAfterFinish())
    *_, after, _ = episode(stopping, BaselineAgent(stopping))
    assert after["status"][0] == CRASHED and after["crossed"][0]
    assert np.isnan(after["lap_time"][0])
    assert after["crossing_time"][0] == info["lap_time"][0]
    # A time-out after the finish crossed too; one that stopped, as well.
    late = CourseEnv(OPEN, weights=WEIGHTS, stop=StopAfterFinish(window=0.2))
    *_, cut, _ = episode(late, Braking(late))
    assert cut["status"][0] == TIMEOUT and cut["crossed"][0]
    stops = CourseEnv(OPEN, weights=WEIGHTS, stop=StopAfterFinish())
    *_, done, _ = episode(stops, Braking(stops))
    assert done["status"][0] == FINISHED and done["crossed"][0]
    assert done["crossing_time"][0] == done["lap_time"][0]


def test_a_lap_held_on_the_floor_crosses_nothing():
    env = CourseEnv(COURSE)
    result = fly(ConstantAgent([-1.0, 0.0, 0.0, 0.0]), env)
    assert result["status"][0] == TIMEOUT and not result["crossed"][0]
    assert result["gates"][0] == 0


def test_fly_gives_a_lap_that_crossed_every_gate_and_the_crossing_time():
    """The crash after the finish: every gate counted (the last one crossed
    while the lap went on), the last gate's time the environment's crossing
    time, the same as the lap time without the rule."""
    plain = fly(BaselineAgent(env := CourseEnv(COURSE)), env, record=True)
    stopping = CourseEnv(COURSE, stop=StopAfterFinish())
    result = fly(BaselineAgent(stopping), stopping, record=True)
    assert result["status"][0] == CRASHED and result["crossed"][0]
    assert result["gates"][0] == len(COURSE.gates)
    assert result["pass_times"][0, -1] == pytest.approx(plain["lap_time"][0], abs=1e-12)
    np.testing.assert_allclose(
        result["pass_times"][0, :-1], plain["pass_times"][0, :-1], atol=1e-12
    )


def test_endings_by_hand():
    status = np.array([FINISHED, CRASHED, CRASHED, TIMEOUT, TIMEOUT, FLYING, CRASHED])
    crossed = np.array([True, True, False, True, False, False, True])
    assert endings(status, crossed) == {
        "finished": 1,
        "crashed": 3,
        "timeout": 2,
        "crashed_after_finish": 2,
        "timeout_after_finish": 1,
    }
    assert after_finish(endings(status, crossed), 10) == (
        "20.0 % crossed the finish and crashed stopping; "
        "10.0 % crossed it and did not stop in time"
    )
    assert after_finish(endings(status[:1], crossed[:1]), 1) == ""


def test_a_drawn_evaluation_counts_the_crashes_after_the_finish(monkeypatch):
    """`evaluate_drawn` makes its own environment: the baseline flies the one
    it made."""
    made = []

    class Kept(CourseEnv):
        def __post_init__(self) -> None:
            super().__post_init__()
            made.append(self)

    class Follower:
        def act(self, observations, rng=None):
            if not hasattr(self, "baseline"):
                self.baseline = BaselineAgent(made[-1])
            return self.baseline.act(observations)

    monkeypatch.setattr("jineta.picadero.training.CourseEnv", Kept)
    result = evaluate_drawn(Follower(), COURSE, n=3, stop=StopAfterFinish())
    assert result.success_rate == 0.0
    assert result.endings()["crashed_after_finish"] == 3
    np.testing.assert_array_equal(result.gates, [4, 4, 4])


def test_the_training_log_counts_the_crashes_after_the_finish(tmp_path):
    """A few updates of a random policy, drone 0 replaced by the baseline that
    crashes after the finish: the log's new columns count it, within the
    crashes, and the viewer reads the share."""
    env = CourseEnv(COURSE, n=4, stop=StopAfterFinish())
    baseline = BaselineAgent(env)
    original = env.step

    def step(action):
        action = np.array(action, dtype=float)
        action[0] = baseline.act(None)[0]
        return original(action)

    env.step = step
    obs, _ = env.reset(seed=0)
    agent = Agent.create(obs.shape[1], 4, (8,), np.random.default_rng(1))
    agent.normalizer.update(np.vstack([obs, obs + 1]))
    run_training(
        env, 2000, tmp_path, lambda a: ((0.0,), {}, None), agent=agent,
        settings=PPOSettings(rollout_steps=250, freeze_normalizer=True),
        evaluate_every=100,
    )  # fmt: skip
    assert LOG_COLUMNS[-2:] == ("crashed_after_finish", "timeout_after_finish")
    with open(tmp_path / "log.csv", encoding="ascii") as file:
        rows = list(csv.DictReader(file))
    after = sum(int(r["crashed_after_finish"]) for r in rows)
    assert after >= 1
    for row in rows:
        assert int(row["crashed_after_finish"]) <= int(row["crashed"])
        assert int(row["timeout_after_finish"]) <= int(row["timeout"])
    log = Run(tmp_path).log()
    episodes = np.maximum([float(r["episodes"]) for r in rows], 1.0)
    np.testing.assert_allclose(
        log.crashed_after_finish,
        [int(r["crashed_after_finish"]) for r in rows] / episodes,
    )


def test_a_log_from_before_has_no_crashes_after_the_finish(tmp_path):
    (tmp_path / "log.csv").write_text(
        "iteration,steps,episodes,finished,crashed,timeout,mean_lap_time\n"
        "1,100,4,1,2,1,6.5\n",
        encoding="ascii",
    )
    assert np.isnan(read_log(tmp_path / "log.csv")[0]["crashed_after_finish"])
    log = Run(tmp_path).log()
    assert log.crashed == pytest.approx([0.5])
    assert np.all(np.isnan(log.crashed_after_finish))


def test_recorded_laps_and_the_viewer_tell_a_crash_after_the_finish():
    stopping = CourseEnv(COURSE, n=2, stop=StopAfterFinish())
    baseline = BaselineAgent(stopping)

    class FirstFliesSecondFalls:
        def act(self, observations, rng=None):
            action = baseline.act(observations)
            action[1] = [1.0, 0.0, 0.0, 0.0]  # full thrust: into the ceiling
            return action

    result = fly(FirstFliesSecondFalls(), stopping, record=True)
    assert list(result["status"]) == [CRASHED, CRASHED]
    laps = laps_from_flight(result, [0, 1], ["after", "before"])
    plain = CourseEnv(COURSE)
    finished = fly(BaselineAgent(plain), plain, record=True)
    laps += laps_from_flight(finished, [0], ["finished"])
    gates = len(COURSE.gates)
    assert crossed_finish(laps[0], gates) and not crossed_finish(laps[1], gates)
    assert laps[2].status == "finished" and not crossed_finish(laps[2], gates)
    shape = drone_shape(IRIS_DRONE.profile)
    recording = Recording(0, (COURSE,), shape, tuple(laps))
    after = [lap["after_finish"] for lap in summary(recording)["laps"]]
    assert after == [True, False, False]


def test_a_lap_that_crosses_the_finish_and_ends_in_the_same_step():
    """Given 5 ms to stop and four physics steps per command, the braking
    follower's lap ends one physics step after the last gate, within the
    command that crossed it: `fly` never sees it flying past the gate, and
    still counts every gate and the environment's crossing time (the lap time
    without the rule)."""
    plain = CourseEnv(OPEN, weights=WEIGHTS, action_repeat=4)
    finished = fly(Braking(plain), plain, record=True)
    env = CourseEnv(
        OPEN, weights=WEIGHTS, action_repeat=4, stop=StopAfterFinish(window=0.005)
    )
    result = fly(Braking(env), env, record=True)
    assert result["status"][0] == TIMEOUT and result["crossed"][0]
    assert result["gates"][0] == len(OPEN.gates)
    assert result["pass_times"][0, -1] == finished["lap_time"][0]
