"""From a course file and a drone file to a policy that flies them (phase 17).

    python -m taller train courses/first_course.yaml drones/x500.yaml
    python -m taller train courses/mine.yaml drones/my_quad.yaml --steps 3e6

What phase 16 makes true, in one command, with nothing tuned by hand:
  1. the files are read and checked as a training reads them (`taller check`);
  2. the automatic teacher plans its path through the gates, clear of
     everything by the drone's reach, and times it for the weakest drone the
     drone file's ranges draw (or the course is refused, and says why);
  3. the teacher flies 256 drawn drones it never planned for (its laps of the
     first `--swarm` recorded: `1_teacher`);
  4. a policy copies it from 96 other drawn drones, and PPO refines the copy
     for `--steps` steps in the drone's randomised lab over PX4's rate loop,
     the stop after the finish included (`picadero.teacher.learn`; its
     evaluations recorded: `2_training`);
  5. the best agent flies the same 256 drawn drones (its first `--swarm`
     recorded together: `3_policy`), and is kept as `policy.npz`, with its
     world (course, drone, realism): what `riendas` flies through PX4.

Everything goes to `--out` (by default `runs/<drone>_<course file>`), which
can replace a completed run only with --overwrite. Then:

    python -m tribuna <out>                       # the teacher, the training, the swarm
    python -m riendas.standin --agent <out>/policy.npz   # PX4 played by Jineta ...
    python -m riendas --agent <out>/policy.npz           # ... and the policy through it

Each drone at its own pace (phase 20): the policy sees its drone's hover thrust,
measured before the lap, and the teacher times the path for each drone, so a
strong one flies faster than a weak one. `riendas` measures the real drone's.
With --no-thrust every drone flies the weakest's lap, as before phase 20.

Standard uses 96 PPO updates (2,949,120 steps). Use --preset Quick for
24 updates, --preset Extended for 192 or --steps for a custom budget.
"""

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from jineta.campo.course import Course
from jineta.escuadron.referee import FINISHED
from jineta.picadero.drone import Drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.parallel import full_speed
from jineta.picadero.recording import (
    Recording,
    drone_shape,
    laps_from_flight,
    write_recording,
)
from jineta.picadero.schedule import plan_words
from jineta.picadero.teacher import (
    DEMONSTRATORS,
    MEASURE_SEED,
    AutoTeacher,
    learn,
    teacher_lab,
)
from jineta.picadero.training import (
    LAPS_FOLDER,
    after_finish,
    endings,
    evaluate_drawn,
    fly,
    save_recording,
)
from jineta.picadero.world import realism_label
from taller.check import check, read
from taller.folders import destination, safe_name, save_summary
from taller.progress import Progress
from taller.results import PRESETS, measure, thirds_words, warning

STEPS = PRESETS["Standard"]
MEASURED = 256  # drawn drones the teacher and the policy are measured on
SWARM = 64  # of them, recorded to be watched
TEACHER, TRAINING, POLICY = "1_teacher", "2_training", "3_policy"
POLICY_FILE = "policy.npz"


# More workers do not train faster: a step of 12 drones costs nearly what one of
# 96 does, so each extra process adds messages and removes little work. Measured
# on the author's computer (8 cores; HISTORY.md, loose end 81): 4 is the fastest.
MOST_WORKERS = 4


def default_workers(drones: int = DEMONSTRATORS, cores: int | None = None) -> int:
    """The most processes that share `drones` evenly and fit the cores (a
    training splits its drones evenly over its workers)."""
    if cores is None:
        cores = min(os.cpu_count() or 1, MOST_WORKERS)
    return max(w for w in range(1, max(cores, 1) + 1) if drones % w == 0)


def default_out(course_file: Path, drone: Drone) -> Path:
    return Path("runs") / safe_name(f"{drone.name}_{Path(course_file).stem}")


def measured_words(label: str, status, times, crossed, n: int) -> str:
    """One line of a measure: the share that finishes and stops, the lap time,
    and the laps that crossed the finish and did not stop."""
    done = np.asarray(status) == FINISHED
    line = f"{label}: {100 * np.mean(done):.1f} % of {n} drawn drones finish and stop"
    if np.any(done):
        line += f", in {np.mean(np.asarray(times)[done]):.2f} s on average"
    extra = after_finish(endings(status, crossed), n)
    return line + (f" ({extra})" if extra else "")


class Cancelled(Exception):
    """Stop at a stage boundary, unwinding the workers and destination."""


def run(
    course_file: Path,
    drone_file: Path,
    out: Path | None = None,
    steps: int = STEPS,
    workers: int | None = None,
    swarm: int = SWARM,
    seed: int = 0,
    say: Callable[[str], Any] = print,
    measured: int = MEASURED,
    overwrite: bool = False,
    stopped: Callable[[], bool] | None = None,
    on_folder: Callable[[Path], None] | None = None,
    thrust: bool = True,
) -> int:
    """Everything above; returns 0, or 1 when a file is wrong, the course is
    refused or `out` holds an earlier run (each said, nothing trained).
    `measured`: the drawn drones the teacher and the policy are measured on
    (256; fewer in the tests). `thrust`: the policy sees its drone's hover
    thrust and every drone flies at its own pace (phase 20)."""
    full_speed()  # a training usually runs behind other windows
    begin = time.perf_counter()
    progress = Progress(steps, begin)
    output = say

    def emit(message):
        if stopped and stopped():
            raise Cancelled
        output(message)

    emit("Checking files")
    lines, ok = check([Path(course_file), Path(drone_file)])
    say("\n".join(lines))
    if not ok:
        say("Not trained: see the errors above.")
        return 1
    kinds = [read(Path(f)) for f in (course_file, drone_file)]
    if [k[0] for k in kinds] != ["course", "drone"]:
        say("Not trained: give a course file, then a drone file.")
        return 1
    course: Course = kinds[0][1]
    drone: Drone = kinds[1][1]
    out = default_out(course_file, drone) if out is None else Path(out)
    if not overwrite and out.is_dir() and any(out.iterdir()):
        say(f"Not trained: {out} holds an earlier run (use --out or --overwrite).")
        return 1
    emit("Planning the trajectory")
    path, words = plan_words(course, drone, thrust)
    say(words)
    if path is None:
        say("Not trained: the automatic teacher cannot fly this course.")
        return 1
    workers = default_workers() if workers is None else workers
    if (
        steps < 1
        or workers < 1
        or DEMONSTRATORS % workers
        or swarm < 0
        or measured < 1
        or seed < 0
    ):
        say("Not trained: invalid training settings.")
        return 1
    try:
        with destination(out, overwrite) as work:
            progress.folder = work
            if on_folder:
                on_folder(work)
            try:
                _train(
                    course,
                    drone,
                    work,
                    steps,
                    workers,
                    swarm,
                    seed,
                    emit,
                    measured,
                    progress,
                    path,
                    thrust,
                )
                save_summary(work, progress.data)
            except Cancelled:
                progress.stage("cancelled")
                raise
            except BaseException as error:
                progress.stage("failed", error=str(error))
                raise
    except (ValueError, OSError) as error:
        say(f"Not trained: {error}")
        return 1
    minutes = (time.perf_counter() - begin) / 60
    say(
        f"Done in {minutes:.1f} min. The policy, with its world: "
        f"{out / POLICY_FILE}\n"
        f"  watch it:            python -m tribuna {out}\n"
        f"  fly it through PX4:  python -m riendas.standin --agent "
        f"{out / POLICY_FILE}  (and in another window: python -m riendas "
        f"--agent {out / POLICY_FILE})"
    )
    return 0


def _train(
    course, drone, out, steps, workers, swarm, seed, say, measured, progress, path,
    thrust,
):  # fmt: skip
    stop = StopAfterFinish()
    realism = teacher_lab(drone, thrust)
    shape = drone_shape(drone.profile, drone.build)
    label = realism_label(realism, stop)
    effects = {"realism": realism, "profile": drone.profile, "stop": stop}

    # The teacher on the drones the policy will be measured on.
    env = CourseEnv(course, n=measured, **effects)
    teacher = AutoTeacher(env)
    say("Measuring the teacher")
    progress.stage(
        "teacher",
        course=course.name,
        drone=drone.name,
        workers=workers,
        seed=seed,
        requested=steps,
        measured=measured,
        recorded=min(measured, swarm),
        measurement_seed=MEASURE_SEED,
        validation_size=64,
        thrust=thrust,
    )
    flown = env.n
    lap = fly(teacher, env, seed=MEASURE_SEED, record=True)
    say(
        measured_words(
            "The teacher", lap["status"], lap["lap_time"], lap["crossed"], flown
        )
    )
    reference = measure(
        lap["status"], lap["lap_time"], lap["crossed"], lap["clearance"],
        lap["hover_thrust"],
    )  # fmt: skip
    say(thirds_words(reference["thirds"]))
    keep = range(min(swarm, flown))
    laps = laps_from_flight(lap, keep, [f"drawn drone {i + 1}" for i in keep])
    info = {"teacher": True, "drone": drone.name, "flown_in": label}
    recording = Recording(0, (course,), shape, tuple(laps), info, (path,))
    write_recording(out / TEACHER / LAPS_FOLDER, f"{0:012d}", recording)

    progress.stage("imitation", teacher=reference)
    # The copy, then PPO.
    say(
        f"Learning from it: {steps:,} steps of PPO over {workers} worker(s) "
        f"(watch: python -m tribuna {out})"
    )

    def report(row: dict[str, Any]) -> None:
        say(progress.update(row))

    best, _ = learn(
        course, drone, steps, out / TRAINING, workers=workers, stop=stop,
        seed=seed, report=report, realism=realism,
    )  # fmt: skip
    say("Final evaluation")
    progress.stage("evaluation")

    # The best agent on the same drawn drones, the first `swarm` recorded.
    result = evaluate_drawn(
        best, course, measured, MEASURE_SEED, record=swarm > 0, keep=swarm, **effects
    )
    words = measured_words(
        "The policy", result.statuses, result.lap_times, result.crossed, measured
    )
    say(words)
    policy = measure(
        result.statuses, result.lap_times, result.crossed, result.clearances,
        result.hover_thrust,
    )  # fmt: skip
    say(thirds_words(policy["thirds"]))
    done = np.isfinite(result.lap_times)
    if np.any(done):
        closest = 100 * float(np.min(result.clearances[done]))
        say(f"  closest to anything, of those: {closest:.1f} cm")
    if swarm > 0:
        save_recording(
            out / POLICY, best, (course,), result.laps, shape,
            {"swarm": True, "flown_in": label}, (path,),
        )  # fmt: skip
    notice = warning(reference, policy)
    if notice:
        say(notice)
    best.save(out / POLICY_FILE)
    progress.stage(
        "completed", policy=policy, warning=notice, agent_steps=best.info["steps"]
    )
