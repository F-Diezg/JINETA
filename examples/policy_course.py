"""Fly a trained policy and draw its lap next to the classical baseline's.

    python -m examples.policy_course                      # policies/first_course.npz
    python -m examples.policy_course runs/first_course/best.npz
    python -m examples.policy_course runs/realism/margin/best.npz --lab
    python -m examples.policy_course runs/x500_course/margin/best.npz

Prints the policy's lap (mean action), its success rate with its own noise, and
the baseline's lap; the figure shows both paths from above and from the side,
the policy's coloured by speed. The policy flies in its own world (phase 15:
its course, its drone, the effects it was trained with, its own numbers
rather than drawn ones; an agent from before phase 15 keeps no course and
flies the first course, on the Iris); a policy trained with the stop after the
finish (phase 12) flies with it (its lap goes on until it stops). `--lab`
flies it in the motion-capture lab (`realism.LAB`: motor lag, ground effect,
sensors, 20 ms of latency; over PX4's loop if it was trained over it),
`--ideal` in the ideal simulator; `--course` on another course.
"""

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from examples.iris_course import COURSE_FILE, draw_course
from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.picadero.baseline import BaselineSettings, baseline_flight
from jineta.picadero.drone import IRIS_DRONE
from jineta.picadero.env import CourseEnv
from jineta.picadero.realism import IDEAL, LAB
from jineta.picadero.training import evaluate, fly
from jineta.picadero.world import WORLD_KEY, realism_label, world_of

POLICY_FILE = Path(__file__).resolve().parent.parent / "policies" / "first_course.npz"
# The baseline's best settings on the first course (examples.baseline_course).
BASELINE = BaselineSettings(5.0, 8.0, 5.0, 3.0, approach=2.0)


def baseline_states(course, profile=IRIS_DRONE.profile) -> tuple[np.ndarray, float]:
    """The baseline's lap of a course: its states and lap time."""
    flight, pilot = baseline_flight(course, BASELINE, 1, profile)
    states = [flight.states[0].copy()]
    while not flight.referee.ended[0]:
        flight.step(pilot)
        states.append(flight.states[0].copy())
    return np.array(states), float(flight.referee.lap_time[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy", nargs="?", default=str(POLICY_FILE))
    parser.add_argument("--lab", action="store_true", help="fly in realism.LAB")
    parser.add_argument("--ideal", action="store_true", help="fly in realism.IDEAL")
    parser.add_argument("--course", help="a course file (default: the agent's)")
    args = parser.parse_args()

    agent = Agent.load(args.policy)
    course = args.course or (None if WORLD_KEY in agent.info else COURSE_FILE)
    world = world_of(agent, None if course is None else load_course(course))
    if world.course is None:
        parser.error("the agent was trained on random courses: give --course")
    world = world.nominal()
    if args.lab:
        world = replace(world, realism=replace(LAB, autopilot=world.realism.autopilot))
    elif args.ideal:
        world = replace(world, realism=IDEAL)
    course = world.course
    effects = world.env_kwargs()
    lap = fly(agent, CourseEnv(course, n=1, **effects), record=True)
    result = evaluate(agent, course, n=256, **effects)
    states = lap["states"]
    speed = np.linalg.norm(states[:, 3:6], axis=1)
    reference, reference_lap = baseline_states(course, world.drone.profile)

    details = {k: v for k, v in agent.info.items() if k != WORLD_KEY}
    print(f"{course.name}, {world.drone.name}, policy {args.policy} ({details}):")
    print(f"  flown in: {realism_label(world.realism, world.stop)}")
    if result.finished:
        print(f"  mean action: finished in {result.lap_time:.2f} s", end="")
    else:
        print(f"  mean action: {result.status} after {result.gates} gates", end="")
    print(f", closest approach {100 * result.clearance:.1f} cm, top speed ", end="")
    print(f"{speed.max():.2f} m/s")
    print(f"  with its noise: {100 * result.success_rate:.0f} % of 256 laps finish")
    print(f"  classical baseline: {reference_lap:.2f} s")

    fig, (top, side) = plt.subplots(
        1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.6]}
    )
    draw_course(course, top, side)
    top.plot(
        reference[:, 1], reference[:, 0], "--", color="0.5", lw=1, label="baseline"
    )
    side.plot(reference[:, 0], -reference[:, 2], "--", color="0.5")
    dots = top.scatter(states[:, 1], states[:, 0], c=speed, s=4, cmap="viridis")
    side.scatter(states[:, 0], -states[:, 2], c=speed, s=4, cmap="viridis")
    fig.colorbar(dots, ax=side, label="policy speed [m/s]")
    top.legend(loc="lower right")
    top.set(xlabel="East [m]", ylabel="North [m]", title="From above", aspect="equal")
    side.set(
        xlabel="North [m]", ylabel="Altitude [m]", title="From the side", aspect="equal"
    )
    outcome = f"lap {result.lap_time:.2f} s" if result.finished else result.status
    fig.suptitle(
        f"{course.name}: learned policy ({outcome}) against the baseline "
        f"({reference_lap:.2f} s)"
    )
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
