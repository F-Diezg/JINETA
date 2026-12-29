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

Phase 17: the courses are flown `--workers` at a time (each in its own
process; PPO, after them, one course at a time over the workers), and each
course keeps its laps for the viewer in `--out/<drone>_<course>/`: the
teacher's and its copy's on the first `--laps` drawn drones (`1_teacher`,
`2_copy`), PPO's evaluations (`3_ppo`, with its log and agents), and the
copy itself (`copy.npz`, in its world: `record_agent` and `riendas` fly
it). `python -m tribuna <out>/X500_random3` plays them in that order. The
CSV also says how many drawn drones crossed the finish and then crashed
stopping.

Phase 20: the policies see their drone's hover thrust and every drone flies at
its own pace; with `--no-thrust`, all at the weakest's, as before.
"""

import argparse
import csv
import multiprocessing as mp
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from examples.iris_course import COURSE_FILE
from examples.train_realism import MEASURE_SEED, STOP
from jineta.campo.course import Course, load_course
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.courses import random_course
from jineta.picadero.drone import Drone, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.plan import PlanError
from jineta.picadero.realism import Realism
from jineta.picadero.recording import (
    Recording,
    drone_shape,
    laps_from_flight,
    write_recording,
)
from jineta.picadero.teacher import (
    TEACHER_SEED,
    AutoTeacher,
    demonstrators,
    learn,
    teach,
    teacher_lab,
)
from jineta.picadero.training import (
    LAPS_FOLDER,
    RECORDED_LAPS,
    endings,
    evaluate_drawn,
    fly,
    save_recording,
)
from jineta.picadero.world import World, realism_label, world_info

DRONES = ("drones/iris.yaml", "drones/x500.yaml")
GOOD = 0.95  # the share of drawn drones a course is judged by
COLUMNS = (
    "drone", "course", "gates", "refused", "scheduled_s", "teacher_share",
    "teacher_s", "copy_share", "copy_s", "ppo_share", "ppo_s", "seconds",
    "teacher_crashed_after", "copy_crashed_after", "ppo_crashed_after",
)  # fmt: skip
# *_crashed_after (phase 17): the share of the drawn drones that crossed the
# finish and then touched something while stopping.
# A course's folder (phase 17): its stages in the order the viewer plays them.
TEACHER, COPY, PPO_STAGE = "1_teacher", "2_copy", "3_ppo"
COPY_AGENT = "copy.npz"


def finished(share: float, times: np.ndarray) -> tuple[float, float]:
    done = np.isfinite(times)
    return share, float(np.mean(times[done])) if np.any(done) else float("nan")


def crashed_after(counts: dict[str, int], n: int) -> float:
    """The share of n laps that crossed the finish and crashed stopping."""
    return counts["crashed_after_finish"] / n


@dataclass(frozen=True)
class Job:
    """One drone on one course (what a worker is given; it can be pickled):
    `folder` gets its laps and its copy."""

    drone_file: str
    name: str
    course: Course
    folder: Path
    drones: int
    seed: int
    stop: bool
    laps: int
    thrust: bool = True


def world_of(job: Job) -> tuple[Drone, Realism, StopAfterFinish | None]:
    drone = load_drone(job.drone_file)
    return drone, teacher_lab(drone, job.thrust), STOP if job.stop else None


def recorded(result: dict, count: int, label: str) -> tuple:
    keep = range(min(count, len(result["status"])))
    return tuple(laps_from_flight(result, keep, [f"{label} {i + 1}" for i in keep]))


def teach_one(job: Job) -> dict:
    """The plan or its refusal, the teacher and its copy on `job.drones` drawn
    drones (see the module); the first `job.laps` drones' laps of each are
    recorded in `job.folder` (TEACHER and COPY), the copy kept as COPY_AGENT.
    Returns the course's row (without PPO's numbers)."""
    begin = time.perf_counter()
    drone, realism, stop = world_of(job)
    row = {key: "" for key in COLUMNS}
    row.update(drone=drone.name, course=job.name, gates=len(job.course.gates))
    effects = {"realism": realism, "profile": drone.profile, "stop": stop}
    measured = CourseEnv(job.course, n=job.drones, **effects)
    try:
        teacher = AutoTeacher(measured)
    except PlanError as error:
        row.update(refused=str(error), seconds=round(time.perf_counter() - begin))
        return row
    record = job.laps > 0
    lap = fly(teacher, measured, seed=MEASURE_SEED, record=record)
    times = np.where(lap["status"] == FINISHED, lap["lap_time"], np.nan)
    share, mean = finished(float(np.mean(lap["status"] == FINISHED)), times)
    row.update(
        scheduled_s=teacher.schedule.finish_time, teacher_share=share, teacher_s=mean
    )
    after = endings(lap["status"], lap["crossed"])
    row["teacher_crashed_after"] = crashed_after(after, job.drones)
    shape = drone_shape(drone.profile, drone.build)
    label = realism_label(realism, stop)
    paths = (teacher.schedule.plan.polyline(),)
    if record:
        info = {"teacher": True, "drone": drone.name, "flown_in": label}
        laps = recorded(lap, job.laps, "drawn drone")
        teacher_laps = Recording(0, (job.course,), shape, laps, info, paths)
        write_recording(job.folder / TEACHER / LAPS_FOLDER, f"{0:012d}", teacher_laps)
    try:
        demo = CourseEnv(job.course, n=demonstrators(realism), **effects)
        agent = teach(demo, seed=job.seed + TEACHER_SEED)
    except ValueError as error:  # no demonstration finished
        row.update(refused=str(error), seconds=round(time.perf_counter() - begin))
        return row
    agent.info.update(world_info(World(job.course, drone, realism, stop)))
    agent.info.update(
        course=job.course.name, drone=drone.name, stop=job.stop, hover_thrust=job.thrust
    )
    job.folder.mkdir(parents=True, exist_ok=True)
    agent.save(job.folder / COPY_AGENT)
    copy = evaluate_drawn(
        agent, job.course, job.drones, MEASURE_SEED, record=record, **effects
    )
    row.update(
        zip(
            ("copy_share", "copy_s"),
            finished(copy.success_rate, copy.lap_times),
            strict=True,
        )
    )
    row["copy_crashed_after"] = crashed_after(copy.endings(), job.drones)
    if record:
        save_recording(
            job.folder / COPY, agent, (job.course,), copy.laps[: job.laps], shape,
            {"copy": True, "flown_in": label}, paths,
        )  # fmt: skip
    row["seconds"] = round(time.perf_counter() - begin)
    return row


def refine_one(job: Job, row: dict, refine: int, workers: int) -> dict:
    """PPO on the copy kept by `teach_one` for `refine` steps
    (`picadero.teacher.learn`, as `train_realism --teacher`; phase 17: with
    its overrun penalty of 1 per metre after the finish, which phase 16's
    survey left at 0), in `job.folder / PPO_STAGE` (its log, its
    agents and, with laps, its evaluations' laps), and the best agent on the
    same drawn drones."""
    begin = time.perf_counter()
    drone, realism, stop = world_of(job)
    best, _ = learn(
        job.course, drone, refine, job.folder / PPO_STAGE,
        agent=Agent.load(job.folder / COPY_AGENT), workers=workers, stop=stop,
        seed=job.seed, record=job.laps > 0, realism=realism,
    )  # fmt: skip
    effects = {"realism": realism, "profile": drone.profile, "stop": stop}
    ppo = evaluate_drawn(best, job.course, job.drones, MEASURE_SEED, **effects)
    row = dict(row)
    row.update(
        zip(
            ("ppo_share", "ppo_s"),
            finished(ppo.success_rate, ppo.lap_times),
            strict=True,
        )
    )
    row["ppo_crashed_after"] = crashed_after(ppo.endings(), job.drones)
    row["seconds"] = row["seconds"] + round(time.perf_counter() - begin)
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
    parser.add_argument(
        "--laps", type=int, default=RECORDED_LAPS, help="recorded per course (0: none)"
    )
    parser.add_argument("--no-stop", action="store_true", help="laps end at the gate")
    parser.add_argument(
        "--no-thrust", action="store_true", help="every drone at the weakest's pace"
    )
    parser.add_argument("--out", default="runs/teacher_survey")
    args = parser.parse_args()
    if args.courses < 0 or args.drones < 1 or args.train < 0 or args.laps < 0:
        parser.error("--courses, --train and --laps must be >= 0, --drones >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    courses = [("first", load_course(COURSE_FILE))]
    courses += [(f"random{i}", random_course(rng)) for i in range(args.courses)]
    jobs = [
        Job(
            str(drone_file), name, course, out_dir / f"{drone}_{name}",
            args.drones, args.seed, not args.no_stop, args.laps, not args.no_thrust,
        )
        for drone_file in args.drone or DRONES
        for drone in [load_drone(drone_file).name]
        for name, course in courses
    ]  # fmt: skip
    print(f"{len(jobs)} courses to fly, {args.workers} at a time", flush=True)
    names = [name for name, _ in courses]
    rows: dict[int, dict] = {}

    def keep(i: int, row: dict) -> None:
        """Note a row (printed; the CSV rewritten in the jobs' order)."""
        rows[i] = row
        print(
            ", ".join(f"{key} {row[key]}" for key in COLUMNS if row[key] != ""),
            flush=True,
        )
        with open(out_dir / "survey.csv", "w", newline="", encoding="ascii") as file:
            writer = csv.DictWriter(file, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows[k] for k in sorted(rows))

    # The teacher and its copy on every course, `--workers` at a time; then
    # PPO on the first `--train` courses, one after the other, each over the
    # workers.
    for i, row in enumerate(teach_rows(jobs, args.workers)):
        keep(i, row)
    for i, job in enumerate(jobs):
        if names.index(job.name) < args.train and rows[i]["refused"] == "":
            keep(i, refine_one(job, rows[i], int(args.refine), args.workers))
    print("\n".join(summary([rows[k] for k in sorted(rows)])))
    print(f"Laps for the viewer: python -m tribuna {out_dir}/<drone>_<course>")


def teach_rows(jobs: list[Job], workers: int):
    """`teach_one` for every job, `workers` at a time (each in its own process,
    as `ParallelEnv`'s, started with "spawn"), in the jobs' order."""
    if workers == 1:
        yield from map(teach_one, jobs)
        return
    # One thread of linear algebra per process: the workers share the cores.
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(workers) as pool:
        yield from pool.imap(teach_one, jobs)


if __name__ == "__main__":
    main()
