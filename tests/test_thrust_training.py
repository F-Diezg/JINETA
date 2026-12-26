"""Training with the drone's thrust (phase 20, step 4): the lab of the recipe,
how the thirds of thrust are measured and said, the option that trains as
before, and a policy that uses the number: the strong drones fly faster, and a
strong drone told it is weaker slows down."""

import dataclasses

import numpy as np
import pytest

from examples import teacher_survey
from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.escuadron.referee import CRASHED, FINISHED, TIMEOUT
from jineta.picadero import teacher
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.realism import RANDOMISED_PX4_LAB
from jineta.picadero.schedule import plan_words
from jineta.picadero.teacher import HOVER_THRUST_ERROR, teach, teacher_lab
from jineta.picadero.training import evaluate_drawn, fly, thirds
from jineta.picadero.world import realism_for, world_of
from taller import train
from taller.__main__ import main
from taller.folders import SUMMARY, snapshot
from taller.results import measure, thirds_words

COURSE = "courses/first_course.yaml"
X500 = load_drone("drones/x500.yaml")
FIRST = load_course(COURSE)


def test_the_lab_shows_the_thrust_unless_told_not_to():
    before = realism_for(X500, RANDOMISED_PX4_LAB)
    assert teacher_lab(X500, thrust=False) == before
    assert teacher_lab(X500) == dataclasses.replace(
        before, hover_thrust_error=HOVER_THRUST_ERROR
    )


def test_the_copy_has_more_drones_to_learn_every_pace_from(monkeypatch):
    """384 drones demonstrate where each flies at its own pace, 96 where all fly
    the weakest's (training as before), in the recipe and in the survey; PPO's
    drones stay 96."""
    asked, refined = [], []

    def demonstrated(env, seed):
        asked.append(env.n)
        if len(asked) > 3:
            raise ValueError("enough")
        return Agent.create(4, 4, (4,), np.random.default_rng(0))

    monkeypatch.setattr(teacher, "teach", demonstrated)
    monkeypatch.setattr(teacher, "train", lambda *a, **k: refined.append(k["n"]))
    teacher.learn(FIRST, X500, 1, "unused")
    for thrust in (True, False):
        lab = teacher_lab(X500, thrust)
        teacher.learn(FIRST, X500, 1, "unused", realism=lab)
    assert asked == [384, 384, 96] and refined == [96, 96, 96]
    monkeypatch.setattr(teacher_survey, "teach", demonstrated)
    short = dataclasses.replace(FIRST, time_limit=0.5)
    for thrust in (True, False):
        job = teacher_survey.Job(
            "drones/x500.yaml", "first", short, None, 2, 7, True, 0, thrust
        )
        assert teacher_survey.teach_one(job)["refused"] == "enough"
    assert asked[3:] == [384, 96]


# ---- by thirds of thrust ---------------------------------------------------------


def test_the_thirds_by_hand():
    """Seven drones: the three that need most thrust to hover (0.8, 0.75, 0.7)
    are the weakest third, then two and two."""
    hover = np.array([0.5, 0.8, 0.6, 0.75, 0.55, 0.7, 0.65])
    status = np.array([FINISHED, CRASHED, FINISHED, FINISHED, FINISHED, TIMEOUT, 2])
    times = np.array([5.0, np.nan, 6.2, 7.0, 5.4, np.nan, np.nan])
    weak, middle, strong = thirds(hover, status, times)
    assert (weak["n"], weak["finished"], weak["seconds"]) == (3, 1, 7.0)
    assert (middle["n"], middle["finished"], middle["seconds"]) == (2, 1, 6.2)
    assert (strong["n"], strong["finished"]) == (2, 2)
    assert strong["seconds"] == pytest.approx(5.2)
    assert weak["thrust_to_weight"] == pytest.approx([1 / 0.8, 1 / 0.7])
    assert strong["thrust_to_weight"] == pytest.approx([1 / 0.55, 1 / 0.5])
    none = thirds(hover, np.full(7, CRASHED), times)
    assert none[0]["seconds"] is None and none[0]["finished"] == 0
    words = thirds_words([weak, middle, none[2]])
    assert words.endswith(
        "weakest 33 % in 7.00 s, middle 50 % in 6.20 s, strongest 0 %"
    )


def test_a_measure_has_them_only_with_the_drones_thrusts():
    status, ones = np.full(3, FINISHED), np.ones(3)
    assert "thirds" not in measure(status, ones, ones, ones)
    parts = measure(status, ones, ones, ones, np.array([0.5, 0.6, 0.7]))["thirds"]
    assert [part["n"] for part in parts] == [1, 1, 1]


def test_a_measured_drone_keeps_the_thrust_it_was_drawn_with():
    """Each drone's true hover thrust as its lap started, though it restarts
    with another as soon as the lap ends."""
    short = dataclasses.replace(FIRST, time_limit=0.5)
    env = CourseEnv(short, n=5, realism=teacher_lab(X500), profile=X500.profile)

    class Idle:
        def act(self, observations, rng=None):
            return np.zeros((len(observations), 4))

    lap = fly(Idle(), env, seed=9)
    env.reset(seed=9)
    np.testing.assert_array_equal(lap["hover_thrust"], env.hover_thrust)
    drawn = evaluate_drawn(
        Idle(), short, 5, 9, realism=teacher_lab(X500), profile=X500.profile
    )
    np.testing.assert_array_equal(drawn.hover_thrust, env.hover_thrust)


def test_the_plan_says_the_strongest_drones_time_too():
    _, words = plan_words(FIRST, X500)
    assert words.endswith("6.55 s for the weakest drawn X500, 4.84 s for the strongest")
    _, before = plan_words(FIRST, X500, thrust=False)
    assert before.endswith("6.55 s for the weakest drawn X500")


# ---- the option that trains as before --------------------------------------------


def test_the_command_line_hands_on_the_option(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "run", lambda *a, **k: calls.append(k) or 0)
    main(["train", COURSE, "drones/x500.yaml"])
    main(["train", COURSE, "drones/x500.yaml", "--no-thrust"])
    assert calls == [{}, {"thrust": False}]


@pytest.mark.parametrize("thrust", [True, False])
def test_a_run_with_the_thrust_or_as_before(tmp_path, thrust):
    said = []
    out = tmp_path / "run"
    code = train.run(
        COURSE, "drones/x500.yaml", out, steps=1, workers=1, swarm=0,
        say=said.append, measured=9, thrust=thrust,
    )  # fmt: skip
    text = "\n".join(said)
    assert code == 0, text
    assert text.count("by thirds of thrust: weakest ") == 2
    assert ("for the strongest" in text) == thrust
    data = snapshot(out / SUMMARY)
    assert data["thrust"] is thrust
    for who in ("teacher", "policy"):
        assert sum(part["n"] for part in data[who]["thirds"]) == 9
    agent = Agent.load(out / train.POLICY_FILE)
    assert world_of(agent).realism == teacher_lab(X500, thrust)
    assert bool(agent.info["hover_thrust"]) is thrust


def test_the_survey_has_it_too():
    job = teacher_survey.Job("drones/x500.yaml", "first", FIRST, None, 4, 7, True, 0)
    assert teacher_survey.world_of(job)[1] == teacher_lab(X500)
    before = dataclasses.replace(job, thrust=False)
    assert teacher_survey.world_of(before)[1] == teacher_lab(X500, thrust=False)


# ---- a policy that uses it -------------------------------------------------------


def test_the_copy_flies_the_strong_faster_and_slows_down_when_told_it_is_weak():
    """The copy of the teacher (no PPO), 48 drawn X500s it never saw: the
    strongest third at least 0.8 s faster than the weakest; the same drones
    told that they need 5 % more thrust than they do to hover: the strongest
    third flies more slowly."""
    effects = {
        "realism": teacher_lab(X500),
        "profile": X500.profile,
        "stop": StopAfterFinish(),
    }
    agent = teach(CourseEnv(FIRST, n=96, **effects), seed=17)
    lap = fly(agent, CourseEnv(FIRST, n=48, **effects), seed=12345)
    weak, _, strong = thirds(lap["hover_thrust"], lap["status"], lap["lap_time"])
    assert strong["finished"] >= 13 and weak["finished"] >= 10
    assert weak["seconds"] - strong["seconds"] > 0.8

    class Told:
        def act(self, observations, rng=None):
            observations = observations.copy()
            observations[:, -1] *= 1.05
            return agent.act(observations, rng)

    told = fly(Told(), CourseEnv(FIRST, n=48, **effects), seed=12345)
    np.testing.assert_array_equal(told["hover_thrust"], lap["hover_thrust"])
    best = np.argsort(lap["hover_thrust"])[:16]
    both = best[(told["status"][best] == 1) & (lap["status"][best] == 1)]
    slower = (told["lap_time"] - lap["lap_time"])[both]
    assert len(both) >= 10
    assert np.mean(slower) > 0.1 and np.mean(slower > 0.0) > 0.9
