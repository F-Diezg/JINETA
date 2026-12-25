"""The phase's measure (examples.thrust_report, phase 20, step 6): the verdict
by hand, the lies told to a policy, the same drones for both, and what cannot
be compared."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from examples import thrust_report
from examples.thrust_report import Told, report, verdict
from jineta.doma.policy import Agent
from jineta.picadero.teacher import teacher_lab
from jineta.picadero.world import world_info, world_of

ROOT = Path(__file__).resolve().parent.parent
BEFORE = ROOT / "policies" / "teacher_x500_first.npz"


def laps(times, finished):
    """Drones from the weakest to the strongest."""
    n = len(times)
    status = np.where(np.arange(n) < finished, 1, 2)[::-1]
    return {
        "hover_thrust": np.linspace(0.8, 0.5, n),
        "status": status,
        "lap_time": np.where(status == 1, times, np.nan),
    }


def test_the_verdict_by_hand():
    before = laps(np.full(200, 7.0), 200)
    # 2 of 200 fewer: exactly one point; 6.5 s, the strongest third 6.0 s.
    times = np.full(200, 6.75)
    times[-66:] = 6.0
    good = verdict(before, laps(times, 198))
    assert [words.split()[0] for words in good] == ["yes", "yes", "yes"]
    assert "+1.0 points" in good[0] and "+0.50 s" in good[1] and "+1.00 s" in good[2]
    bad = verdict(before, laps(np.full(200, 6.7), 197))
    assert [words.split()[0] for words in bad] == ["NO", "NO", "NO"]
    none = verdict(before, laps(np.full(200, 6.0), 0))
    assert [words.split()[0] for words in none] == ["NO", "NO", "NO"]


def test_a_lie_changes_only_the_last_number():
    class Echo:
        def act(self, observations, rng=None):
            return observations

    seen = np.arange(6.0).reshape(2, 3)
    told = Told(Echo(), lambda h: 2.0 * h).act(seen)
    np.testing.assert_array_equal(told, [[0, 1, 4], [3, 4, 10]])
    assert seen[0, 2] == 2.0  # what was given is left as it was


@pytest.fixture
def blind(tmp_path):
    """The policy of before with the hover thrust among its inputs, unused."""
    agent = Agent.load(BEFORE).widened(1)
    world = world_of(agent)
    world = dataclasses.replace(world, realism=teacher_lab(world.drone))
    agent.info.update(world_info(world), hover_thrust=True)
    agent.save(tmp_path / "blind.npz")
    return tmp_path / "blind.npz"


def test_a_policy_that_does_not_use_it_is_found_out(blind, monkeypatch):
    """The same drones for both policies; told a lie, this one flies on as fast:
    it gains nothing and the report says so."""
    monkeypatch.setattr(thrust_report, "ERRORS", (0.1,))
    said = []
    assert not report(blind, BEFORE, n=12, seed=5, say=said.append)
    text = "\n".join(said)
    assert text.count("by thirds of thrust") == 2
    assert "NO " in text and "told +10 %: " in text
    (lie,) = [words for words in said if "told it hovers at" in words]
    assert "100 % finish, +0.00 s a lap" in lie


def test_what_cannot_be_compared(blind):
    with pytest.raises(ValueError, match="does not see"):
        report(BEFORE, BEFORE, n=3)
    with pytest.raises(ValueError, match="other drones"):
        report(blind, ROOT / "policies" / "teacher_iris_first.npz", n=3)
