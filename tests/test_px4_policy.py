"""The first policy trained over PX4's rate loop (policies/px4_course.npz,
phase 14b, trained in Claude's workspace): it flies the first course over
PX4's loop and not over Jineta's (the mirror of phase 11's policy), and it
flies a share of the drones of the narrowed randomised lab. Its numbers are
regression values: on another computer the network's products round
differently in the last digits."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.jinete.px4 import PX4RateParams
from jineta.picadero.env import CourseEnv
from jineta.picadero.realism import IDEAL, PX4_LAB, RANDOMISED_PX4_LAB
from jineta.picadero.training import evaluate_drawn, fly
from tests.test_env import COURSE_FILE

ROOT = Path(__file__).resolve().parent.parent
POLICY = Agent.load(ROOT / "policies" / "px4_course.npz")
COURSE = load_course(COURSE_FILE)
PX4_ALONE = dataclasses.replace(IDEAL, autopilot=PX4RateParams())


def test_it_flies_the_course_over_px4s_loop_and_not_over_jinetas():
    over_px4 = fly(POLICY, CourseEnv(COURSE, realism=PX4_ALONE))
    assert over_px4["status"][0] == FINISHED
    assert over_px4["lap_time"][0] == pytest.approx(3.395, abs=0.05)
    over_jineta = fly(POLICY, CourseEnv(COURSE))
    assert over_jineta["status"][0] != FINISHED
    lab = fly(POLICY, CourseEnv(COURSE, realism=PX4_LAB))
    assert lab["status"][0] == FINISHED


def test_it_flies_a_share_of_the_drawn_drones():
    """On 64 drones it never flew (the measure's seed): measured on 1024 of
    them, 31 %; phase 11's policy flies 1 % of them."""
    result = evaluate_drawn(POLICY, COURSE, 64, 12345, realism=RANDOMISED_PX4_LAB)
    assert result.success_rate > 0.15
    assert np.all(result.clearances[np.isfinite(result.lap_times)] >= 0.0)
