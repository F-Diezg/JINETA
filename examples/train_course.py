"""Train the Iris to fly the first course with reinforcement learning (PPO).

    python -m examples.train_course
    python -m examples.train_course --steps 20e6 --refine 10e6 --drones 256 --seed 1
    python -m examples.train_course --workers 8      # the drones split over 8 cores
    python -m examples.train_course --course courses/mine.yaml --drone drones/x500.yaml

Two stages: first the policy learns to fly the course (`--steps`), then it keeps
learning with every sphere of its hitbox 5 cm larger (`--refine`), so that it
keeps the 5 cm from everything that the baseline's robust laps keep. (With the
margin from the start, crashes are so frequent that the policy learns to wait
until the time limit.) Every update prints a line (how the episodes ended, the
lap times, the spread of the actions); every 10 updates the deterministic policy
(the mean action) flies a lap. Each stage writes its log (`log.csv`) and agents
(`best.npz`, the fastest lap so far, preferring laps that keep the margin;
`last.npz`) to `<out>/fly` and `<out>/margin`. At the end the best agent is
measured against the classical baseline (6.77 s); `python -m
examples.policy_course <out>/margin/best.npz` draws its lap.

Every evaluation's laps are recorded with the agent that flew them (phase 13;
`--no-record` to keep none): `python -m tribuna <out>`, in another window,
shows the policy learning, live while the training goes on and afterwards.

Another course or drone (phase 15): `--course` a course file, `--drone` a drone
file (`drones/`); every agent keeps them (its world), so what flies it again
flies it on them. The classical baseline's 6.77 s is the first course's, with
the Iris.

Training is repeatable: the same seed on the same computer gives the same
numbers. On another computer the numbers differ from the last digits on (the
matrix products), and a training is a long chain of them, so its result
differs too: a seed is not a recipe for the same policy everywhere.
"""

import argparse
import time

import numpy as np

from examples.iris_course import COURSE_FILE
from jineta.campo.course import load_course
from jineta.doma.ppo import PPOSettings
from jineta.picadero.drone import IRIS_DRONE, load_drone
from jineta.picadero.training import (
    TRAINING_MARGIN,
    TRAINING_WEIGHTS,
    evaluate,
    train,
)

BASELINE_LAP = 6.773  # [s], examples.baseline_course


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=float, default=20e6, help="first stage")
    parser.add_argument("--refine", type=float, default=10e6, help="with the margin")
    parser.add_argument("--drones", type=int, default=256, help="drones at once")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--workers", type=int, default=1, help="processes (must divide --drones)"
    )
    parser.add_argument("--out", default="runs/first_course", help="output folder")
    parser.add_argument("--course", default=str(COURSE_FILE), help="a course file")
    parser.add_argument("--drone", help="a drone file (default: the Iris)")
    parser.add_argument(
        "--no-record", action="store_true", help="keep no laps for the viewer"
    )
    args = parser.parse_args()

    course = load_course(args.course)
    drone = load_drone(args.drone) if args.drone else IRIS_DRONE
    settings = PPOSettings()
    begin = time.perf_counter()
    print(
        f"{course.name}, {drone.name}: {args.drones} drones "
        f"({args.workers} processes), "
        f"{args.steps:.3g} steps, seed {args.seed}, reward {TRAINING_WEIGHTS}"
    )
    if not args.no_record:
        print(f"Watch it learn (in another window): python -m tribuna {args.out}")

    def report(row: dict) -> None:
        lap = row["mean_lap_time"]
        line = (
            f"{row['steps'] / 1e6:7.2f} M steps {row['seconds']:6.0f} s | "
            f"episodes {row['episodes']:4d}: finished {row['finished']:4d} "
            f"crashed {row['crashed']:4d} timeout {row['timeout']:3d} | "
            f"return {row['mean_return']:6.2f} | lap {lap:5.2f} s | "
            f"spread {row['std']:.3f}"
        )
        if row.get("eval_status") is not None:
            line += f" | mean action: {row['eval_status']}"
            if row["eval_status"] == "finished":
                line += f" {row['eval_lap_time']:.2f} s"
            else:
                line += f" ({row['eval_gates']} gates)"
        print(line, flush=True)

    print("Stage 1: learning to fly the course")
    agent, _ = train(
        course,
        int(args.steps),
        f"{args.out}/fly",
        n=args.drones,
        seed=args.seed,
        settings=settings,
        margin=0.0,
        report=report,
        workers=args.workers,
        record=not args.no_record,
        drone=drone,
    )
    print(f"Stage 2: keeping {100 * TRAINING_MARGIN:.0f} cm from everything")
    agent, _ = train(
        course,
        int(args.refine),
        f"{args.out}/margin",
        n=args.drones,
        seed=args.seed + 1,
        settings=PPOSettings(learning_rate=1e-4),
        margin=TRAINING_MARGIN,
        agent=agent,
        report=report,
        workers=args.workers,
        record=not args.no_record,
        drone=drone,
    )
    minutes = (time.perf_counter() - begin) / 60.0
    result = evaluate(agent, course, n=256, seed=args.seed, profile=drone.profile)
    print(f"\nTrained in {minutes:.1f} min. Best agent ({args.out}/margin/best.npz):")
    print(
        f"  mean action: {result.status}"
        + (f" in {result.lap_time:.2f} s" if result.finished else "")
        + f", {result.gates} gates, closest approach {100 * result.clearance:.1f} cm"
    )
    print(
        f"  with its noise: {100 * result.success_rate:.0f} % of 256 laps finish"
        + (
            f", in {result.mean_lap_time:.2f} s on average"
            if np.isfinite(result.mean_lap_time)
            else ""
        )
    )
    print(f"  classical baseline (the first course, the Iris): {BASELINE_LAP:.2f} s")


if __name__ == "__main__":
    main()
