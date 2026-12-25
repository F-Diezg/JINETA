"""Did knowing its drone's thrust make a policy faster, and as safe? (phase 20)

    python -m examples.thrust_report runs/x500_thrust/policy.npz
        --against policies/teacher_x500_first.npz

Two policies of the same drone on the same course, one that sees its drone's
hover thrust and one that does not (`--against`), on the same `--drones` drawn
drones (1024: with 256, chance alone moves a share near 97 % by about a point),
each in its own world, the stop included if it was trained with it:
  - how many finish and stop, in how long, and by thirds of thrust;
  - the measure agreed for the phase: at most 1 point fewer, at least 0.4 s less
    on average and 0.8 s in the strongest third.
Then what the policy does with the number:
  - told a lie: the strongest third is told that it is as weak as the middle of
    the weakest third. A policy that uses the number slows down; one that does
    not flies the same. (Many crash too: it matters that the number is right.)
  - told a little wrong: every drone's number off by the same share, from -10 %
    to +10 %: how well it has to be measured.
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jineta.campo.course import course_to_dict
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.env import CourseEnv
from jineta.picadero.teacher import MEASURE_SEED
from jineta.picadero.training import fly, thirds
from jineta.picadero.world import world_of
from taller.results import thirds_words

FEWER = 1.0  # points fewer that finish and stop, at most
FASTER = 0.4  # s less a lap, at least
STRONG = 0.8  # s less a lap in the strongest third, at least
ERRORS = (-0.10, -0.05, 0.05, 0.10)


class Told:
    """An agent told another hover thrust than the one measured: `change` takes
    the numbers it should see (n,) and gives the ones it sees."""

    def __init__(self, agent: Agent, change: Callable[[np.ndarray], np.ndarray]):
        self.agent, self.change = agent, change

    def act(self, observations: np.ndarray, rng=None) -> np.ndarray:
        observations = observations.copy()
        observations[:, -1] = self.change(observations[:, -1])
        return self.agent.act(observations, rng)


def flown(agent: Any, world, n: int, seed: int) -> dict[str, np.ndarray]:
    return fly(agent, CourseEnv(world.course, n=n, **world.env_kwargs()), seed=seed)


def line(label: str, lap: dict[str, np.ndarray]) -> str:
    done = lap["status"] == FINISHED
    time = f" in {np.mean(lap['lap_time'][done]):.2f} s" if np.any(done) else ""
    return f"{label}: {100 * np.mean(done):.1f} % of {len(done)} finish{time}"


def verdict(before: dict[str, np.ndarray], after: dict[str, np.ndarray]) -> list[str]:
    """The measure agreed for the phase, line by line."""
    done = [lap["status"] == FINISHED for lap in (before, after)]
    points = 100.0 * (np.mean(done[0]) - np.mean(done[1]))
    gains = [
        np.mean(before["lap_time"][done[0]]) - np.mean(after["lap_time"][done[1]])
        if np.any(done[0]) and np.any(done[1])
        else np.nan
    ]
    strong = [
        thirds(lap["hover_thrust"], lap["status"], lap["lap_time"])[2]["seconds"]
        for lap in (before, after)
    ]
    gains.append(np.nan if None in strong else strong[0] - strong[1])
    rows = (
        (
            f"{points:+.1f} points fewer finish (at most {FEWER:.1f})",
            points <= FEWER + 1e-9,
        ),
        (f"{gains[0]:+.2f} s less a lap (at least {FASTER:.1f})", gains[0] >= FASTER),
        (
            f"{gains[1]:+.2f} s less in the strongest third (at least {STRONG:.1f})",
            gains[1] >= STRONG,
        ),
    )
    return [f"  {'yes' if ok else 'NO '}  {words}" for words, ok in rows]


def lie(agent: Agent, world, honest: dict[str, np.ndarray], seed: int) -> str:
    """The strongest third told it is as weak as the middle of the weakest."""
    hover = honest["hover_thrust"]
    order = np.argsort(-hover, kind="stable")
    parts = np.array_split(order, 3)
    weak = np.median(hover[parts[0]])
    lap = flown(Told(agent, lambda h: np.full_like(h, weak)), world, len(hover), seed)
    strong = parts[2]
    both = strong[
        (honest["status"][strong] == FINISHED) & (lap["status"][strong] == FINISHED)
    ]
    share = 100 * np.mean(lap["status"][strong] == FINISHED)
    said = f"the strongest third told it hovers at {weak:.2f}: {share:.0f} % finish"
    if len(both) == 0:
        return said
    slower = np.mean((lap["lap_time"] - honest["lap_time"])[both])
    return f"{said}, {slower:+.2f} s a lap"


def report(
    policy: str | Path,
    against: str | Path,
    n: int = 1024,
    seed: int = MEASURE_SEED,
    say: Callable[[str], Any] = print,
) -> bool:
    """Everything above; True when the three measures agreed are met."""
    agents = [Agent.load(p) for p in (against, policy)]
    worlds = [world_of(a) for a in agents]
    if worlds[1].realism.hover_thrust_error is None:
        raise ValueError(f"{policy} does not see its drone's thrust")
    same = worlds[0].drone.name == worlds[1].drone.name
    if not same or course_to_dict(worlds[0].course) != course_to_dict(worlds[1].course):
        raise ValueError("the two policies are of other drones or other courses")
    laps = []
    for path, agent, world in zip((against, policy), agents, worlds, strict=True):
        lap = flown(agent, world, n, seed)
        laps.append(lap)
        say(line(str(path), lap))
        say(thirds_words(thirds(lap["hover_thrust"], lap["status"], lap["lap_time"])))
    if not np.array_equal(laps[0]["hover_thrust"], laps[1]["hover_thrust"]):
        raise ValueError("the two policies did not fly the same drones")
    say("Agreed for the phase:")
    lines = verdict(*laps)
    say("\n".join(lines))
    say("What it does with the number:")
    say("  " + lie(agents[1], worlds[1], laps[1], seed))
    for error in ERRORS:
        told = Told(agents[1], lambda h, e=error: h * (1.0 + e))
        say(line(f"  told {100 * error:+.0f} %", flown(told, worlds[1], n, seed)))
    return all(words.startswith("  yes") for words in lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("policy", help="a policy that sees its drone's hover thrust")
    parser.add_argument(
        "--against",
        default="policies/teacher_x500_first.npz",
        help="one of the same drone and course that does not",
    )
    parser.add_argument("--drones", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=MEASURE_SEED)
    args = parser.parse_args()
    if args.drones < 3:
        parser.error("--drones must be >= 3")
    report(args.policy, args.against, args.drones, args.seed)


if __name__ == "__main__":
    main()
