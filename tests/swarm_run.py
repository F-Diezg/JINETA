"""A made-up training folder with many drones per recording, for the viewer's
tests (phase 18): recordings of `drones` laps on the first course, each lap
flown along a polyline through the gates' centres (shifted a little per
lap), ending in every way the viewer colours, and a log.

Nothing here is flown by the simulator: it is only for drawing. A lap's
attitude leans towards where it goes, so a drone drawn turned the wrong way
shows."""

import csv
from pathlib import Path

import numpy as np

from jineta.campo.course import Course, load_course
from jineta.picadero.drone import load_drone
from jineta.picadero.recording import (
    DroneShape,
    Lap,
    Recording,
    drone_shape,
    write_recording,
)
from jineta.picadero.training import LAPS_FOLDER

ROOT = Path(__file__).resolve().parents[1]
FIRST = load_course(ROOT / "courses" / "first_course.yaml")
STEP = 0.02  # [s] between samples, as the environment's
SPEED = 3.0  # [m/s]
TILT = 0.25  # [rad] the lean towards where the lap goes

# How lap k ends, by k % 8: five finish, one crashes half way, one runs out of
# time, one crosses every gate and crashes stopping (after the finish).
ENDINGS = ("finished",) * 5 + ("crashed", "timeout", "after")


def waypoints(course: Course) -> np.ndarray:
    start = np.array([course.start[0], course.start[1], -0.25])
    centres = [np.asarray(g.center, dtype=float) for g in course.gates]
    beyond = centres[-1] + np.array([1.5, 0.0, 0.0])
    return np.vstack([start, *centres, beyond])


def along(points: np.ndarray, distance: np.ndarray) -> np.ndarray:
    """Points at these distances along a polyline."""
    pieces = np.linalg.norm(np.diff(points, axis=0), axis=1)
    ends = np.concatenate([[0.0], np.cumsum(pieces)])
    return np.stack([np.interp(distance, ends, points[:, i]) for i in range(3)], 1)


def leaning(velocity: np.ndarray) -> np.ndarray:
    """Attitudes [w, x, y, z] (BODY -> NED) leaning TILT towards each velocity:
    a turn about the horizontal axis across it (nose down when moving
    forward)."""
    flat = velocity * [1.0, 1.0, 0.0]
    norm = np.linalg.norm(flat, axis=1, keepdims=True)
    heading = np.where(norm > 1e-9, flat / np.maximum(norm, 1e-9), [1.0, 0.0, 0.0])
    # Pitching forward about the axis heading x down = (-hy, hx, 0) turns the
    # nose down (FRD, z down): about that axis by -TILT.
    axis = np.stack([-heading[:, 1], heading[:, 0], np.zeros(len(heading))], 1)
    half = -TILT / 2.0
    return np.column_stack([np.full(len(axis), np.cos(half)), np.sin(half) * axis])


def lap(k: int, course: Course, ending: str) -> Lap:
    spread = [0.0, 0.25 * ((k % 7) - 3), 0.2 * ((k // 7) % 3 - 1)]
    path = waypoints(course) + np.array(spread) * [
        [0.0],
        *[[1.0]] * len(course.gates),
        [1.0],
    ]
    length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
    speed = SPEED * (1.0 + 0.01 * (k % 7))
    full = length / speed
    gates = len(course.gates)
    end = {"crashed": 0.45, "timeout": 0.3}.get(ending, 1.0) * full
    times = np.arange(0.0, end + STEP / 2, STEP)
    positions = along(path, speed * times)
    velocity = (
        np.gradient(positions, STEP, axis=0) if len(times) > 1 else np.zeros((1, 3))
    )
    crossed = gates if ending in ("finished", "after") else 1
    pass_times = np.full(gates, np.nan)
    pass_times[:crossed] = np.linspace(0.2, 0.85, gates)[:crossed] * full
    crashed = ending in ("crashed", "after")
    return Lap(
        course=0,
        label="mean action" if k == 0 else f"drawn drone {k}",
        status={"after": "crashed"}.get(ending, ending),
        lap_time=round(full, 4) if ending == "finished" else np.nan,
        gates=crossed,
        pass_times=pass_times,
        clearance=0.2,
        crash_time=times[-1] if crashed else np.nan,
        crash_point=positions[-1] if crashed else np.full(3, np.nan),
        crash_kind="wall" if crashed else "",
        times=times,
        positions=positions,
        attitudes=leaning(velocity),
    )


def swarm_run(
    folder: Path,
    drone_file: str = "drones/x500.yaml",
    drones: int = 64,
    recordings: int = 2,
    course: Course = FIRST,
    shape: DroneShape | None = None,
) -> Path:
    """Write the run (the drone file's shape, or `shape`); returns its folder."""
    folder = Path(folder)
    if shape is None:
        shape = drone_shape(load_drone(ROOT / drone_file).profile)
    plan = waypoints(course)
    rows = []
    for r in range(recordings):
        steps = 10_000 * (r + 1)
        laps = tuple(lap(k + r, course, ENDINGS[(k + r) % 8]) for k in range(drones))
        info = {"steps": steps, "iteration": r}
        recording = Recording(steps, (course,), shape, laps, info, (plan,))
        write_recording(folder / LAPS_FOLDER, f"{steps:012d}", recording)
        ends = [ENDINGS[(k + r) % 8] for k in range(drones)]
        rows.append(
            {
                "iteration": r,
                "steps": steps,
                "episodes": drones,
                "finished": ends.count("finished"),
                "crashed": ends.count("crashed") + ends.count("after"),
                "timeout": ends.count("timeout"),
                "mean_lap_time": 7.0 - r,
                "mean_return": 10.0 * r,
                "crashed_after_finish": ends.count("after"),
            }
        )
    with open(folder / "log.csv", "w", newline="", encoding="ascii") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return folder
