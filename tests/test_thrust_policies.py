"""The policies of phase 20 (`policies/thrust_*_first.npz`, trained on the
author's computer): each keeps its world, sees its drone's hover thrust and
flies each drone at its own pace. Guarded so that nothing changed later in the
simulator breaks what they learnt without being noticed."""

from pathlib import Path

import numpy as np
import pytest

from examples.thrust_report import Told, flown
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.training import thirds
from jineta.picadero.world import world_of

POLICIES = Path(__file__).resolve().parent.parent / "policies"


@pytest.mark.parametrize(
    "drone, strong, weak", [("X500", 5.58, 6.61), ("Iris", 5.36, 5.93)]
)
def test_each_drone_at_its_own_pace(drone, strong, weak):
    """60 drawn drones: the lap times of 1024 of them (seed 777, thirds of
    thrust) within 0.1 s, nearly all finished and stopped, and the strongest
    third slower when told that it is weak."""
    agent = Agent.load(POLICIES / f"thrust_{drone.lower()}_first.npz")
    world = world_of(agent)
    assert (world.drone.name, world.course.name) == (drone, "First course")
    assert world.realism.hover_thrust_error == 0.03
    assert world.stop is not None and agent.info["hover_thrust"]
    lap = flown(agent, world, 60, seed=5)
    done = lap["status"] == FINISHED
    assert np.mean(done) >= 0.95
    parts = thirds(lap["hover_thrust"], lap["status"], lap["lap_time"])
    assert parts[0]["seconds"] == pytest.approx(weak, abs=0.1)
    assert parts[2]["seconds"] == pytest.approx(strong, abs=0.1)

    middle = np.median(lap["hover_thrust"])
    told = flown(Told(agent, lambda h: np.maximum(h, middle)), world, 60, seed=5)
    both = done & (told["status"] == FINISHED)
    strongest = both & (lap["hover_thrust"] < np.quantile(lap["hover_thrust"], 1 / 3))
    assert np.sum(strongest) >= 10
    assert np.mean((told["lap_time"] - lap["lap_time"])[strongest]) > 0.1
