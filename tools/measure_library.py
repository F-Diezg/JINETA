"""Fly the library's drones and keep how they did (phase 23).

    python -m tools.measure_library [--drones 256] [--only crazyflie ...]
                                    [--quick crazyflie=runs/crazyflie ...]

Each drone of `taller/library.yaml` with the automatic teacher, as `taller train`
measures it: drones drawn from its file's ranges, over PX4's rate loop, with the stop
after the finish; on the first course and on six random ones (seed 7, those of
`examples.teacher_survey`). `--quick` adds the policy of a training already done
(`python -m taller train courses/first_course.yaml drones/<drone>.yaml --preset Quick`),
from its summary. It writes taller/library_flights.json; what is not flown again stays.
Nothing of a drone is changed to make it fly better.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from jineta.campo.course import Course, load_course
from jineta.escuadron.referee import FINISHED
from jineta.picadero.courses import random_course
from jineta.picadero.drone import Drone, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.teacher import MEASURE_SEED, AutoTeacher, teacher_lab
from jineta.picadero.training import fly
from taller.library import DRONES, library

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "taller" / "library_flights.json"
SEED, RANDOM = 7, 6


def courses() -> tuple[Course, list[Course]]:
    rng = np.random.default_rng(SEED)
    first = load_course(ROOT / "courses" / "first_course.yaml")
    return first, [random_course(rng, name=f"Random {i}") for i in range(RANDOM)]


def flown(drone: Drone, course: Course, n: int) -> dict[str, Any]:
    """The share of `n` drawn drones that finish and stop, and their mean time [s]."""
    env = CourseEnv(
        course, n=n, realism=teacher_lab(drone), profile=drone.profile,
        stop=StopAfterFinish(),
    )  # fmt: skip
    try:
        lap = fly(AutoTeacher(env), env, seed=MEASURE_SEED)
    finally:
        env.close()
    done = np.asarray(lap["status"]) == FINISHED
    time = float(np.mean(np.asarray(lap["lap_time"])[done])) if done.any() else None
    return dict(
        finished=round(float(np.mean(done)), 4),
        lap_time=None if time is None else round(time, 3),
    )


def trained(folder: Path, drone: Drone, course: Course) -> dict[str, Any]:
    """What the policy of a training of this drone on this course did, from its
    summary."""
    report = json.loads((folder / "jineta/summary.json").read_text(encoding="utf-8"))
    if [report["drone"], report["course"]] != [drone.name, course.name]:
        raise SystemExit(f"{folder}: not a training of the {drone.name}")
    policy = report["policy"]
    time = policy["seconds"]
    return dict(
        finished=round(policy["finished"] / policy["n"], 4),
        lap_time=None if time is None else round(time, 3),
        steps=report["requested"],
        seed=report["seed"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--drones", type=int, default=256)
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--quick", nargs="*", default=[], metavar="DRONE=RUN")
    args = parser.parse_args(argv)
    kept = json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}
    drones = kept.get("drones", {})
    quick = dict(item.split("=", 1) for item in args.quick)
    first, others = courses()
    for entry in library():
        now = drones.setdefault(entry.key, {})
        drone = load_drone(DRONES / entry.file)
        if args.only is None or entry.key in args.only:
            now["first"] = flown(drone, first, args.drones)
            now["random"] = [flown(drone, course, args.drones) for course in others]
            print(entry.key, now["first"], [lap["finished"] for lap in now["random"]])
        if entry.key in quick:
            now["quick"] = trained(Path(quick[entry.key]), drone, first)
            print(entry.key, "quick", now["quick"])
    note = "written by `python -m tools.measure_library`; see its docstring"
    data = dict(note=note, flown=args.drones, seed=SEED, drones=drones)
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
