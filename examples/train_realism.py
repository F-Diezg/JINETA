"""Train the Iris to fly the first course for real: every effect of a real lab,
a different drone every episode, and a stop after the finish (phase 12).

    python -m examples.train_realism --workers 8
    python -m examples.train_realism --start policies/first_course.npz --workers 8
    python -m examples.train_realism --steps 20e6 --refine 10e6 --drones 1024

The drones fly in `RANDOMISED_LAB` (motor lag, ground effect, motion-capture
sensors, latency 0-40 ms, mass, inertia, thrust, drag and motor lag drawn every
episode) and must stop after the last gate (`StopAfterFinish`). With
`--px4-loop` (phase 14b) they fly over PX4's rate loop, its K drawn per drone,
from the narrowed ranges (`RANDOMISED_PX4_LAB`): a policy for a drone flown
through PX4. A policy trained over Jineta's faster loop crashes over PX4's,
and continued straight in the randomised lab over it, it did not learn again
(8 M steps in Claude's workspace, not one drawn drone finished); first
`--warmup` steps over PX4's loop alone (no lab, the profile's drone; stage
`warmup`, from the `--start` agent), then the randomised lab from its best
agent, learned (phase 14b):

    python -m examples.train_realism --px4-loop --start policies/first_course.npz
        --no-stop --warmup 10e6 --refine 20e6 --workers 8 --drones 1024
        --out runs/px4_course

From scratch (the default) it trains in two stages as phase 11 did: first
without the 5 cm margin (`--steps`), then with it (`--refine`), from the first
stage's best agent. With `--start` it continues a trained agent (phase 11's
policy, widened by one input for the stop's flag) with the margin from the
start, at a smaller learning rate, for `--refine` steps.

Every 10 updates and at the end the mean action flies 64 drawn drones.
The agent that flies the most of them (then the fastest, or the one passing
the most gates while none finishes) is kept (`best.npz`). At the end the best
agent is measured on 256 drones it never flew (another seed), next to the
phase 11 policy and the classical baseline in the same conditions (the
baseline through the same interface, reading the same estimate; it was not
designed to stop, and on this course it cannot: it is measured without the
stop).

Another course or drone (phase 15): `--course` a course file, `--drone` a drone
file (`drones/`), whose own ranges and PX4 parameters the lab then draws and
flies (`world.realism_for`); every agent keeps them. The first course's phase
11 policy and baseline settings are measured only on the first course with the
Iris.

A drone of its own can start from a policy of another (`--start`, with
`--px4-loop --warmup`), as the Iris's PX4 policy started from phase 11's. For
the X500 that did not learn its randomised lab (phase 15: 20 M + 20 M, 20 M
and 22 M steps on the author's computer, at most 0.4 % of 256 drawn drones):
the Iris's policy leans 35-48 degrees within 0.6 s of the take-off, which
the weaker half of the drawn X500s cannot do without sinking, and the policy
cannot tell which drone it flies. `--imitate-baseline` (phase 15b) starts
instead from a policy that imitates the path follower slowed down
(`imitation.TEACHER`, chosen on the first course) flying 96 drones of the
target lab, then refines it for `--refine` steps with the margin, its
observation normaliser kept fixed, the imitated policy itself competing for
`best.npz`; the teacher cannot stop, so it needs `--no-stop`. At the end the
teacher is measured beside the agent, on the same drones (phase 15b, Claude's
workspace: 1 min; the imitated policy finishes 256/256 in 8.65 s, the teacher
254/256 in 8.62 s; PPO's 0.25 M steps only made it slower):

    python -m examples.train_realism --drone drones/x500.yaml --px4-loop
        --imitate-baseline --no-stop --refine 245760 --drones 128
        --out runs/x500_imitation

Every evaluation's laps (8 of its drawn drones) are recorded with the agent
that flew them (phase 13; `--no-record` to keep none): `python -m tribuna
<out>`, in another window, shows the policy learning, both stages.
"""

import argparse
import dataclasses
import time
from pathlib import Path

import numpy as np

from examples.iris_course import COURSE_FILE
from jineta.campo.course import Course, load_course
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.picadero.baseline import BaselineAgent, BaselineSettings
from jineta.picadero.drone import IRIS_DRONE, Drone, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.imitation import TEACHER, imitate_baseline
from jineta.picadero.realism import IDEAL, RANDOMISED_LAB, RANDOMISED_PX4_LAB, Realism
from jineta.picadero.training import (
    TRAINING_MARGIN,
    TRAINING_WEIGHTS,
    evaluate_drawn,
    fly,
    train,
)
from jineta.picadero.world import realism_for

STOP = StopAfterFinish()
# The baseline's best settings on the first course (examples.baseline_course).
BASELINE = BaselineSettings(5.0, 8.0, 5.0, 3.0, approach=2.0)
MEASURE_SEED = 12345  # drones never flown in training (which judges with seed 0)


def measure(
    agent: Agent,
    course,
    label: str,
    n: int = 256,
    realism: Realism = RANDOMISED_LAB,
    drone: Drone = IRIS_DRONE,
) -> None:
    """The mean action on n drawn drones (the stop included when the agent has
    the flag)."""
    stop = STOP if agent.info.get("stop") else None
    result = evaluate_drawn(
        agent, course, n, MEASURE_SEED, realism=realism, stop=stop,
        nearest=int(agent.info.get("nearest", 0)), profile=drone.profile,
    )  # fmt: skip
    done = np.isfinite(result.lap_times)
    closest = np.min(result.clearances[done]) if np.any(done) else float("nan")
    print(
        f"  {label}: {100 * result.success_rate:.1f} % of {n} drawn drones finish"
        + (" and stop" if stop else "")
        + (
            f", in {result.mean_lap_time:.2f} s on average, closest "
            f"{100 * closest:.1f} cm"
            if np.any(done)
            else ""
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--steps", type=float, default=20e6, help="first stage")
    parser.add_argument("--refine", type=float, default=10e6, help="with the margin")
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--start", help="continue this agent (.npz)")
    start.add_argument(
        "--imitate-baseline",
        action="store_true",
        help="imitate the path follower, then run --refine steps (needs --no-stop)",
    )
    parser.add_argument("--drones", type=int, default=256)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="runs/realism")
    parser.add_argument(
        "--no-stop", action="store_true", help="laps end at the last gate"
    )
    parser.add_argument(
        "--overrun", type=float, default=1.0, help="penalty per metre after the finish"
    )
    parser.add_argument(
        "--no-record", action="store_true", help="keep no laps for the viewer"
    )
    parser.add_argument(
        "--px4-loop",
        action="store_true",
        help="PX4's rate loop, the narrowed ranges (RANDOMISED_PX4_LAB)",
    )
    parser.add_argument(
        "--warmup",
        type=float,
        default=0.0,
        help="with --px4-loop and --start: steps over PX4's loop alone first",
    )
    parser.add_argument("--course", default=str(COURSE_FILE), help="a course file")
    parser.add_argument(
        "--drone", help="a drone file (default: the Iris, the lab's own ranges)"
    )
    args = parser.parse_args()
    if args.imitate_baseline and not args.no_stop:
        parser.error("--imitate-baseline needs --no-stop")
    if args.warmup > 0 and not (args.px4_loop and args.start):
        parser.error("--warmup needs --px4-loop and --start")
    realism = RANDOMISED_PX4_LAB if args.px4_loop else RANDOMISED_LAB
    drone = IRIS_DRONE
    if args.drone:
        drone = load_drone(args.drone)
        realism = realism_for(drone, realism)

    course = load_course(args.course)
    begin = time.perf_counter()
    if not args.no_record:
        print(f"Watch it learn (in another window): python -m tribuna {args.out}")

    def report(row: dict) -> None:
        line = (
            f"{row['steps'] / 1e6:7.2f} M steps {row['seconds']:6.0f} s | "
            f"finished {row['finished']:4d} crashed {row['crashed']:4d} "
            f"timeout {row['timeout']:3d} | return {row['mean_return']:6.2f} | "
            f"lap {row['mean_lap_time']:5.2f} s | spread {row['std']:.3f}"
        )
        if row.get("eval_status") is not None:
            line += f" | drawn drones: {row['eval_status']}"
            if np.isfinite(row["eval_lap_time"]):
                line += f" {row['eval_lap_time']:.2f} s"
        print(line, flush=True)

    stop = None if args.no_stop else STOP
    weights = dataclasses.replace(TRAINING_WEIGHTS, overrun=args.overrun)
    common = {
        "n": args.drones, "realism": realism, "stop": stop,
        "report": report, "workers": args.workers, "weights": weights,
        "record": not args.no_record, "drone": drone,
    }  # fmt: skip
    if args.start or args.imitate_baseline:
        if args.imitate_baseline:
            print("Learning from the path follower in the target lab", flush=True)
            demo = CourseEnv(course, n=96, realism=realism, profile=drone.profile)
            try:
                # Its own draws, apart from PPO's (seed) and the validation's.
                agent = imitate_baseline(demo, TEACHER, seed=args.seed + 17)
            finally:
                demo.close()
            print(f"Teacher finished {agent.info['demonstrations']} laps", flush=True)
        else:
            agent = Agent.load(args.start)
        fixed = args.imitate_baseline or bool(agent.info.get("freeze_normalizer"))
        if stop is not None and not agent.info.get("stop"):
            agent = agent.widened(1)  # the stop's flag
        if args.warmup > 0:
            print(f"Warm-up: {args.start} over PX4's rate loop alone")
            px4_alone = dataclasses.replace(IDEAL, autopilot=realism.autopilot)
            agent, _ = train(
                course, int(args.warmup), f"{args.out}/warmup", seed=args.seed,
                settings=PPOSettings(learning_rate=1e-4, freeze_normalizer=fixed),
                margin=TRAINING_MARGIN, judge_initial=fixed,
                agent=agent, **{**common, "realism": px4_alone},
            )  # fmt: skip
        print("Continuing with every effect and the margin")
        agent, _ = train(
            course, int(args.refine), f"{args.out}/margin", seed=args.seed,
            settings=PPOSettings(learning_rate=1e-4, freeze_normalizer=fixed),
            margin=TRAINING_MARGIN, judge_initial=fixed,
            agent=agent, **common,
        )  # fmt: skip
    else:
        print("Stage 1: every effect, no margin")
        agent, _ = train(
            course, int(args.steps), f"{args.out}/fly", seed=args.seed,
            margin=0.0, **common,
        )  # fmt: skip
        print(f"Stage 2: keeping {100 * TRAINING_MARGIN:.0f} cm from everything")
        agent, _ = train(
            course, int(args.refine), f"{args.out}/margin", seed=args.seed + 1,
            settings=PPOSettings(learning_rate=1e-4), margin=TRAINING_MARGIN,
            agent=agent, **common,
        )  # fmt: skip
    minutes = (time.perf_counter() - begin) / 60.0
    where = "over PX4's rate loop" if args.px4_loop else ""
    print(f"\nTrained in {minutes:.1f} min. In the randomised lab {where}:")
    best = f"best agent ({args.out}/margin/best.npz)"
    measure(agent, course, best, realism=realism, drone=drone)
    if args.imitate_baseline:
        measure_baseline(TEACHER, "its teacher", course, realism, drone)
    if args.drone or Path(args.course).resolve() != COURSE_FILE.resolve():
        return  # phase 11's policy and the baseline's settings: the first course
    phase_11 = Agent.load("policies/first_course.npz")
    measure(phase_11, course, "phase 11 policy", realism=realism)
    measure_baseline(BASELINE, "classical baseline", course, realism, drone)


def measure_baseline(
    settings: BaselineSettings,
    label: str,
    course: Course,
    realism: Realism,
    drone: Drone,
) -> None:
    """Print how many of the 256 measuring drones the path follower flies
    (without the stop, which it was not designed for)."""
    env = CourseEnv(course, n=256, realism=realism, profile=drone.profile)
    lap = fly(BaselineAgent(env, settings), env, seed=MEASURE_SEED)
    done = lap["status"] == 1
    print(
        f"  {label} (path follower, no stop): {100 * np.mean(done):.1f} % finish"
        + (f", in {np.mean(lap['lap_time'][done]):.2f} s" if np.any(done) else "")
    )


if __name__ == "__main__":
    main()
