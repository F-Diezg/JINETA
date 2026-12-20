"""Imitation of a teacher and its hand-off to PPO (phase 15b; the automatic
teacher in training since phase 16)."""

import csv
import sys

import numpy as np
import pytest

from examples import train_realism
from examples.iris_course import COURSE_FILE
from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.picadero.baseline import BaselineAgent, BaselineSettings
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.imitation import fit_actions, imitate
from jineta.picadero.plan import plan_path
from jineta.picadero.realism import RANDOMISED_PX4_LAB
from jineta.picadero.teacher import AutoTeacher, teach
from jineta.picadero.training import evaluate_drawn, fly, run_training
from jineta.picadero.world import realism_for
from tests.test_env import COURSE

X500 = load_drone("drones/x500.yaml")
X500_LAB = realism_for(X500, RANDOMISED_PX4_LAB)


def known(rng, k):
    """Inputs of very different scales and a smooth function of them (each
    output within the actions' [-1, 1])."""
    x = rng.normal(size=(k, 3)) * [1.0, 10.0, 0.1] + [0.0, 5.0, 0.0]
    y = np.stack(
        [
            0.8 * np.sin(x[:, 0]),
            0.05 * x[:, 1] - 0.2,
            0.5 * np.tanh(10.0 * x[:, 0] * x[:, 2]),
        ],
        axis=1,
    )
    return x, y


def test_fit_learns_a_known_function_on_inputs_it_never_saw():
    x, y = known(np.random.default_rng(0), 4096)
    agent = fit_actions(x, y, np.random.default_rng(0), log_std=-1.0)
    assert agent.normalizer.count == 4096
    np.testing.assert_allclose(agent.normalizer.mean, x.mean(axis=0))
    np.testing.assert_allclose(agent.policy.log_std, -1.0)
    test_x, test_y = known(np.random.default_rng(100), 2000)
    error = agent.act(test_x) - test_y
    rms = np.sqrt(np.mean(error**2, axis=0))
    assert np.all(rms < 0.1)  # measured 0.05-0.07; the outputs spread 0.26-0.53
    assert np.all(rms < 0.3 * test_y.std(axis=0))  # 90 % of the variance


def test_fit_refuses_what_it_cannot_learn():
    x, y = known(np.random.default_rng(0), 8)
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="one action per observation"):
        fit_actions(x, y[:7], rng)
    with pytest.raises(ValueError, match="one action per observation"):
        fit_actions(x[:1], y[:1], rng)
    with pytest.raises(ValueError, match=r"\(k, d\)"):
        fit_actions(x[0], y, rng)
    with pytest.raises(ValueError, match="epochs"):
        fit_actions(x, y, rng, epochs=0)


def test_imitate_copies_any_teacher():
    """`imitate` learns whatever flies the drones: here the path follower
    slowed down (phase 15b's teacher), its copy flying drones it never saw."""
    slow = BaselineSettings(
        cruise=3.0, lateral_accel=5.0, braking_accel=4.0, lookahead=3.0, approach=2.0
    )
    env = CourseEnv(COURSE, n=96, realism=X500_LAB, profile=X500.profile)
    student = imitate(env, BaselineAgent(env, slow).act, seed=17)
    assert student.normalizer.count == student.info["steps"] == 550 * 96
    assert student.info["demonstrations"] == 95  # measured (phase 15b)
    np.testing.assert_allclose(student.policy.log_std, np.log(0.06))
    evaluation = evaluate_drawn(
        student, COURSE, n=16, seed=0, realism=X500_LAB, profile=X500.profile
    )
    assert evaluation.success_rate == 1.0
    assert 8.4 < evaluation.mean_lap_time < 8.9  # the teacher's 8.6 s


@pytest.mark.parametrize(
    ("stop", "share"),
    [(None, 30 / 32), (StopAfterFinish(), 0.7)],
    ids=["no stop", "stop"],
)
def test_the_automatic_teachers_copy_flies_other_draws(stop, share):
    """The automatic teacher's copy, fitted on 96 drawn X500s for a lap and a
    half, flies 32 it never saw as fast as its teacher (measured on 128:
    all of them without the stop, 102 that also stop, the others mostly
    touching something while braking after the last gate)."""
    env = CourseEnv(COURSE, n=96, realism=X500_LAB, profile=X500.profile, stop=stop)
    student = teach(env, seed=17)
    teacher = AutoTeacher(env)
    lap_steps = np.ceil(1.5 * teacher.schedule.end_time / env.step_time)
    assert student.info["steps"] == lap_steps * 96
    assert student.info["teacher_lap_time"] == pytest.approx(
        teacher.schedule.finish_time
    )
    assert student.info["teacher_thrust_to_weight"] == pytest.approx(1.114, abs=5e-4)
    copy = evaluate_drawn(
        student, COURSE, n=32, seed=1, realism=X500_LAB, profile=X500.profile, stop=stop
    )
    taught = CourseEnv(COURSE, n=32, realism=X500_LAB, profile=X500.profile, stop=stop)
    flown = fly(AutoTeacher(taught), taught, seed=1)
    finished = flown["status"] == 1
    assert copy.success_rate >= share
    assert copy.mean_lap_time == pytest.approx(
        np.mean(flown["lap_time"][finished]), rel=0.05
    )


def test_imitation_requires_a_finished_demonstration_and_noise():
    env = CourseEnv(COURSE)
    teacher = AutoTeacher(env)
    with pytest.raises(ValueError, match="no demonstration"):
        imitate(env, teacher.act, seed=1, steps=1)
    with pytest.raises(ValueError, match="noise"):
        imitate(env, teacher.act, seed=1, noise=0.0)


def test_initial_agent_can_win_and_short_run_judges_last_update(tmp_path):
    env = CourseEnv(COURSE, n=4)
    obs, _ = env.reset(seed=0)
    agent = Agent.create(obs.shape[1], 4, (8,), np.random.default_rng(42))
    agent.normalizer.update(np.vstack([obs, obs + 1]))
    original = agent.act(obs)
    agent.info["steps"] = 100

    def judge(candidate):
        steps = candidate.info["steps"]
        return (-float(steps), 0.0), {"eval_status": "tested"}, steps

    best, result = run_training(
        env,
        8,
        tmp_path,
        judge,
        agent=agent,
        judge_initial=True,
        settings=PPOSettings(rollout_steps=2, freeze_normalizer=True),
    )
    assert result == 100
    np.testing.assert_array_equal(best.act(obs), original)
    last = Agent.load(tmp_path / "last.npz")
    assert last.info["steps"] == 108
    assert last.info["freeze_normalizer"]
    assert last.normalizer.count == best.normalizer.count == 8
    assert not np.array_equal(last.act(obs), original)
    with open(tmp_path / "log.csv", encoding="ascii") as file:
        rows = list(csv.DictReader(file))
    assert [row["iteration"] for row in rows] == ["0", "1"]
    assert [row["eval_status"] for row in rows] == ["tested", "tested"]


def test_without_freezing_the_normaliser_learns_the_rollouts(tmp_path):
    env = CourseEnv(COURSE, n=4)
    obs, _ = env.reset(seed=0)
    agent = Agent.create(obs.shape[1], 4, (8,), np.random.default_rng(42))
    agent.normalizer.update(np.vstack([obs, obs + 1]))

    def judge(candidate):
        return (0.0, 0.0), {}, None

    run_training(
        env, 8, tmp_path, judge, agent=agent, settings=PPOSettings(rollout_steps=2)
    )
    last = Agent.load(tmp_path / "last.npz")
    assert last.normalizer.count > 2  # the rollout's observations counted
    assert "freeze_normalizer" not in last.info


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--teacher", "--start", "a.npz"], "not allowed"),
        (["--teacher", "--warmup", "1e6"], "no --warmup"),
        (["--imitate-baseline", "--no-stop"], "unrecognized"),
    ],
)
def test_the_command_line_refuses_imitation_it_cannot_do(
    monkeypatch, capsys, argv, message
):
    monkeypatch.setattr(sys, "argv", ["train_realism", *argv])
    with pytest.raises(SystemExit):
        train_realism.main()
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("no_stop", [True, False], ids=["no stop", "stop"])
def test_the_command_line_imitates_the_teacher_then_refines(
    monkeypatch, tmp_path, no_stop
):
    """How `--teacher` is wired (the imitation, training and measures
    stubbed): 96 drones of the target lab with its stop, PPO with the
    normaliser fixed, its rollouts, weights and spread, the teacher measured
    beside the agent."""
    calls = {}
    small = Agent.create(43 + (not no_stop), 4, (8,), np.random.default_rng(0))
    small.info.update(steps=10, demonstrations=3, teacher_lap_time=6.5)

    def imitate(env, seed):
        calls["teach"] = (env.n, env.stop, env.profile, env.realism, seed)
        return small

    def train(course, steps, out, **kwargs):
        calls.setdefault("train", []).append((steps, out, kwargs))
        return kwargs["agent"], None

    monkeypatch.setattr(train_realism, "teach", imitate)
    # PPO is the teacher's recipe (phase 17: `picadero.teacher.learn`).
    monkeypatch.setattr("jineta.picadero.teacher.train", train)
    monkeypatch.setattr(train_realism, "measure", lambda *a, **k: None)
    monkeypatch.setattr(
        train_realism,
        "measure_teacher",
        lambda course, realism, drone, stop: calls.setdefault("measured", []).append(
            stop
        ),
    )
    out = str(tmp_path / "run")
    argv = ["--drone", "drones/x500.yaml", "--px4-loop", "--teacher"]
    argv += ["--refine", "500", "--seed", "3", "--out", out]
    argv += ["--no-stop"] if no_stop else []
    monkeypatch.setattr(sys, "argv", ["train_realism", *argv])
    train_realism.main()

    n, stop, profile, realism, seed = calls["teach"]
    assert (n, seed) == (96, 20) and (stop is None) == no_stop
    assert profile.params.mass == X500.profile.params.mass and realism == X500_LAB
    [(steps, where, kwargs)] = calls["train"]
    assert (steps, where) == (500, f"{out}/margin")
    assert kwargs["agent"] is small and kwargs["stop"] is stop
    assert kwargs["settings"] == train_realism.TEACHER_PPO
    assert kwargs["settings"].freeze_normalizer and kwargs["judge_initial"]
    assert kwargs["settings"].rollout_steps == 320 and kwargs["evaluate_every"] == 4
    assert kwargs["weights"].time == 1.5 and kwargs["weights"].crash == 12.0
    assert kwargs["weights"].overrun == 1.0
    np.testing.assert_allclose(np.exp(small.policy.log_std), 0.035)
    # The planned path, for the viewer (phase 17).
    planned = plan_path(load_course(COURSE_FILE), X500.profile).polyline()
    np.testing.assert_array_equal(kwargs["path"], planned)
    assert kwargs["realism"] == X500_LAB and kwargs["drone"].same_as(X500)
    assert kwargs["margin"] == 0.05
    assert calls["measured"] == [stop]
