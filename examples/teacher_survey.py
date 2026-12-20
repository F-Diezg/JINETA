"""Measure the automatic teacher on random courses, with nothing tuned by hand
(phase 16).

    python -m examples.teacher_survey --courses 20 --drones 256
    python -m examples.teacher_survey --courses 20 --train 6 --refine 737280

For every drone (`--drone`, the Iris's and the X500's files by default) and
every course (the first course, then `--courses` random ones drawn with
`--seed`, `picadero.courses`; 7 by default, not the 2026 whose courses the
teacher was designed on), in the drone's randomised lab over PX4's rate
loop (`RANDOMISED_PX4_LAB` with the drone file's ranges and PX4 parameters),
the stop after the finish included unless `--no-stop`:
  - the path is planned and timed for the weakest drawn drone (or the course
    is refused, and says why);
  - the teacher flies `--drones` drawn drones it plans for: how many finish,
    in how long, against its schedule;
  - its copy (`teacher.teach`, 96 other drones for a lap and a half) flies
    the same drawn drones;
  - on the first `--train` courses, PPO refines the copy for `--refine`
    steps (as `train_realism --teacher`) and the best agent flies them too.
Every row goes to `--out` (CSV); a summary at the end says on how many
courses the teacher and its copy finish 95 % or more of the drawn drones,
and how much PPO took off the lap.
"""

import argparse
import csv
import dataclasses
import time
from pathlib import Path

import numpy as np

from examples.iris_course import COURSE_FILE
from examples.train_realism import MEASURE_SEED, STOP, TEACHER_EXPLORATION, TEACHER_PPO
from jineta.campo.course import load_course
from jineta.escuadron.referee import FINISHED
from jineta.picadero.courses import random_course
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.plan import PlanError
from jineta.picadero.realism import RANDOMISED_PX4_LAB
from jineta.picadero.teacher import AutoTeacher, teach
from jineta.picadero.training import (
    TRAINING_MARGIN,
    TRAINING_WEIGHTS,
    endings,
    evaluate_drawn,
    fly,
    train,
)
from jineta.picadero.world import realism_for

DRONES = ("drones/iris.yaml", "drones/x500.yaml")
GOOD = 0.95  # the share of drawn drones a course is judged by
COLUMNS = (
    "drone", "course", "gates", "refused", "scheduled_s", "teacher_share",
    "teacher_s", "copy_share", "copy_s", "ppo_share", "ppo_s", "seconds",
    "teacher_crashed_after", "copy_crashed_after", "ppo_crashed_after",
)  # fmt: skip
# *_crashed_after (phase 17): the share of the drawn drones that crossed the
# finish and then touched something while stopping.


def finished(share: float, times: np.ndarray) -> tuple[float, float]:
    done = np.isfinite(times)
    return share, float(np.mean(times[done])) if np.any(done) else float("nan")


def crashed_after(counts: dict[str, int], n: int) -> float:
    """The share of n laps that crossed the finish and crashed stopping."""
    return counts["crashed_after_finish"] / n


def survey_one(drone_file, name, course, args, out_dir, refine: int) -> dict:
    """One drone on one course (see the module); PPO for `refine` steps."""
    begin = time.perf_counter()
    drone = load_drone(drone_file)
    realism = realism_for(drone, RANDOMISED_PX4_LAB)
    stop = None if args.no_stop else STOP
    row = {key: "" for key in COLUMNS}
    row.update(drone=drone.name, course=name, gates=len(course.gates))

    def env(n):
        return CourseEnv(course, n=n, realism=realism, profile=drone.profile, stop=stop)

    measured = env(args.drones)
    try:
        teacher = AutoTeacher(measured)
    except PlanError as error:
        row.update(refused=str(error), seconds=round(time.perf_counter() - begin))
        return row
    lap = fly(teacher, measured, seed=MEASURE_SEED)
    times = np.where(lap["status"] == FINISHED, lap["lap_time"], np.nan)
    share, mean = finished(float(np.mean(lap["status"] == FINISHED)), times)
    row.update(
        scheduled_s=teacher.schedule.finish_time, teacher_share=share, teacher_s=mean
    )
    after = endings(lap["status"], lap["crossed"])
    row["teacher_crashed_after"] = crashed_after(after, args.drones)
    demo = env(96)
    try:
        agent = teach(demo, seed=args.seed + 17)
    except ValueError as error:  # no demonstration finished
        row.update(refused=str(error), seconds=round(time.perf_counter() - begin))
        return row
    kwargs = {"realism": realism, "profile": drone.profile, "stop": stop}
    copy = evaluate_drawn(agent, course, args.drones, MEASURE_SEED, **kwargs)
    row.update(
        zip(
            ("copy_share", "copy_s"),
            finished(copy.success_rate, copy.lap_times),
            strict=True,
        )
    )
    row["copy_crashed_after"] = crashed_after(copy.endings(), args.drones)
    if refine > 0:
        agent.policy.log_std[:] = np.log(TEACHER_EXPLORATION)
        best, _ = train(
            course, refine, out_dir / f"{drone.name}_{name}",
            seed=args.seed, settings=TEACHER_PPO, margin=TRAINING_MARGIN,
            judge_initial=True, evaluate_every=4, agent=agent, n=96,
            realism=realism, stop=stop, workers=args.workers, record=False,
            weights=dataclasses.replace(TRAINING_WEIGHTS, time=1.5, crash=12.0),
            drone=drone,
        )  # fmt: skip
        ppo = evaluate_drawn(best, course, args.drones, MEASURE_SEED, **kwargs)
        row.update(
            zip(
                ("ppo_share", "ppo_s"),
                finished(ppo.success_rate, ppo.lap_times),
                strict=True,
            )
        )
        row["ppo_crashed_after"] = crashed_after(ppo.endings(), args.drones)
    row["seconds"] = round(time.perf_counter() - begin)
    return row


def summary(rows: list[dict]) -> list[str]:
    """The summary lines: per drone, on how many courses the teacher and its
    copy finish GOOD or more, the mean lap times, PPO's change."""
    lines = []
    for drone in dict.fromkeys(row["drone"] for row in rows):
        mine = [r for r in rows if r["drone"] == drone]
        planned = [r for r in mine if r["refused"] == ""]
        lines.append(
            f"{drone}: {len(planned)} of {len(mine)} courses planned; the teacher "
            f"finishes {100 * GOOD:.0f} % or more on "
            f"{sum(r['teacher_share'] >= GOOD for r in planned)}, its copy on "
            f"{sum(r['copy_share'] >= GOOD for r in planned)}"
        )
        trained = [r for r in planned if r["ppo_share"] != ""]
        if trained:
            change = np.mean([r["ppo_s"] - r["copy_s"] for r in trained])
            lines.append(
                f"  PPO on {len(trained)}: {100 * GOOD:.0f} % or more on "
                f"{sum(r['ppo_share'] >= GOOD for r in trained)}, the lap "
                f"{change:+.2f} s against the copy on average"
            )
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drone", action="append", help="a drone file (repeat)")
    parser.add_argument("--courses", type=int, default=20, help="random courses")
    # Seed 2026 drew the random courses the teacher was designed on (phase 16):
    # the survey's own are others.
    parser.add_argument("--seed", type=int, default=7, help="of the courses")
    parser.add_argument("--drones", type=int, default=256, help="drawn, measured")
    parser.add_argument("--train", type=int, default=0, help="courses PPO refines")
    parser.add_argument("--refine", type=float, default=737280, help="PPO steps")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--no-stop", action="store_true", help="laps end at the gate")
    parser.add_argument("--out", default="runs/teacher_survey")
    args = parser.parse_args()
    if args.courses < 0 or args.drones < 1 or args.train < 0:
        parser.error("--courses and --train must be >= 0, --drones >= 1")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    courses = [("first", load_course(COURSE_FILE))]
    courses += [(f"random{i}", random_course(rng)) for i in range(args.courses)]
    rows = []
    with open(out_dir / "survey.csv", "w", newline="", encoding="ascii") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for drone_file in args.drone or DRONES:
            for k, (name, course) in enumerate(courses):
                refine = int(args.refine) if k < args.train else 0
                row = survey_one(drone_file, name, course, args, out_dir, refine)
                rows.append(row)
                writer.writerow(row)
                file.flush()
                print(
                    ", ".join(f"{key} {row[key]}" for key in COLUMNS if row[key] != ""),
                    flush=True,
                )
    print("\n".join(summary(rows)))


if __name__ == "__main__":
    main()
