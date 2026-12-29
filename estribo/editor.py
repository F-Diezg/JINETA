"""The course editor's questions (phase 21): what the page asks while a course is
being drawn in 3D.

The page keeps the course being drawn (the contents of a course file, as
`course_to_dict` writes them) and asks here for everything that needs the
simulator: whether it can be flown and what is wrong, the teacher's path, the
text of its file, a lap of the teacher. Nothing here changes the app or a file: a
question is a function of what it is asked and of the drone open in Builder.
So `Desktop.command` answers them without its lock: a lap that takes some
seconds never holds the menus or the closing of the window.

    course:open     {text} -> the course in a file's text, and its first comments
    course:judge    {course, comments} -> the file's text, every problem, the path
    course:pace     {course} -> the planned lap times, in words (~1 s)
    course:drone    the drone open in Builder, to draw it on the start
    course:random   {seed} -> a course drawn at random that can be flown
    course:fly      {course} -> the laps of the teacher with drawn drones (some s)
"""

from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import yaml

from jineta.campo.course import (
    Course,
    course_from_dict,
    course_problems,
    course_to_dict,
    course_yaml,
    draft_course,
    drone_fit,
)
from jineta.jinete.contact import resting_height
from jineta.picadero.courses import random_course
from jineta.picadero.drone import Drone, drone_from_dict
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.plan import PlanError, plan_path
from jineta.picadero.recording import (
    Recording,
    crossed_finish,
    drone_shape,
    laps_from_flight,
    recording_to_dict,
)
from jineta.picadero.schedule import plan_words
from jineta.picadero.teacher import MEASURE_SEED, AutoTeacher, teacher_lab
from jineta.picadero.training import TRAINING_MARGIN, fly
from tribuna.server import drone_json

FLOWN = 16  # drawn drones the teacher flies when asked for a lap
DECIMALS = 6  # of a file's numbers: 30 degrees stay 30 after radians
_flying = Lock()


def _rounded(value: Any, decimals: int = DECIMALS) -> Any:
    if isinstance(value, dict):
        return {k: _rounded(v, decimals) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v, decimals) for v in value]
    # (+ 0.0: no "-0.0" in a file)
    return round(value, decimals) + 0.0 if isinstance(value, float) else value


def contents(course: Course) -> dict[str, Any]:
    """A course as the page keeps it and as its file says it."""
    return _rounded(course_to_dict(course))


def first_comments(text: str) -> str:
    """The comment lines a file starts with: the only ones the editor keeps."""
    lines = []
    for line in text.splitlines():
        if line.strip() and not line.startswith("#"):
            break
        lines.append(line)
    return "\n".join(lines).strip()


@lru_cache(maxsize=4)
def _drone(text: str, folder: Path) -> Drone:
    return drone_from_dict(yaml.safe_load(text), folder)


def selected_drone(app) -> Drone:
    """The drone open in Builder, as last saved."""
    doc = app.builder.docs["drone"]
    if not doc.path:
        raise ValueError("Save the drone first.")
    return _drone(doc.text, doc.path.parent)


def fit_problems(course: Course, drone: Drone) -> list[str]:
    """The places where a drone has less room than a training asks for."""
    params, _, gear, hitbox = drone.profile
    rest = resting_height(gear, params.mass)
    return [
        f"{fit.where}: the {drone.name} "
        + (
            f"does not fit: it reaches {-fit.clearance:.2f} m into {fit.what}"
            if fit.clearance <= 0.0
            else f"has only {fit.clearance:.3f} m to {fit.what} "
            f"(training needs {TRAINING_MARGIN:g} m)"
        )
        for fit in drone_fit(course, hitbox.centers, hitbox.radii, rest)
        if fit.clearance < TRAINING_MARGIN
    ]


def open_text(app, arg) -> dict[str, Any]:
    text = arg["text"]
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Not valid YAML: {error}") from None
    return dict(course=contents(draft_course(data)), comments=first_comments(text))


def judge(app, arg) -> dict[str, Any]:
    """The checks of a training, all of them at once, and the teacher's path."""
    course = draft_course(arg["course"])
    text = course_yaml(contents(course), arg.get("comments", ""))
    reply = dict(text=text, path=None, problems=course_problems(course), drone=None)
    try:
        drone = selected_drone(app)
    except ValueError as error:
        reply["problems"].append(f"drone: {error}")
        return reply
    reply["drone"] = drone.name
    if not reply["problems"]:
        reply["problems"] = fit_problems(course, drone)
    if not reply["problems"]:
        try:
            path = plan_path(course, drone.profile).polyline()
            reply["path"] = np.round(path, 3).tolist()
        except PlanError as error:
            reply["problems"] = [str(error)]
    return reply


def pace(app, arg) -> dict[str, Any]:
    course = course_from_dict(arg["course"])
    return dict(words=plan_words(course, selected_drone(app))[1])


def drone(app, arg) -> dict[str, Any]:
    chosen = selected_drone(app)
    params, _, gear, _ = chosen.profile
    return dict(
        name=chosen.name,
        rest=resting_height(gear, params.mass),
        shape=drone_json(drone_shape(chosen.profile, chosen.build)),
    )


def surprise(app, arg) -> dict[str, Any]:
    """A random course (as those a policy can be trained on), to the centimetre,
    that the drone fits and the teacher has a path for."""
    seed = int(arg["seed"])
    rng = np.random.default_rng(seed)
    while True:
        course = random_course(rng, name=f"Random {seed}")
        data = _rounded(course_to_dict(course), 2)
        if not judge(app, {"course": data})["problems"]:
            return dict(text=course_yaml(data))


def fly_lap(app, arg) -> dict[str, Any]:
    """The automatic teacher with `FLOWN` drones drawn from the drone's ranges, in
    the world they train in and with the stop after the finish: whether the course
    can be flown before spending a training on it."""
    course = course_from_dict(arg["course"])
    chosen = selected_drone(app)
    if not _flying.acquire(blocking=False):
        raise ValueError("A lap is already being flown.")
    try:
        env = CourseEnv(
            course,
            n=FLOWN,
            realism=teacher_lab(chosen),
            profile=chosen.profile,
            stop=StopAfterFinish(),
        )
        try:
            result = fly(AutoTeacher(env), env, seed=MEASURE_SEED, record=True)
        finally:
            env.close()
    finally:
        _flying.release()
    laps = laps_from_flight(result, range(FLOWN), [str(i + 1) for i in range(FLOWN)])
    shape = drone_shape(chosen.profile, chosen.build)
    recording = Recording(0, (course,), shape, tuple(laps), {"teacher": True})
    written = recording_to_dict(recording)["laps"]
    for lap, data in zip(laps, written, strict=True):
        data["after_finish"] = crossed_finish(lap, len(course.gates))
        # Every other sample and the last: the page draws between them.
        last = len(data["times"]) - 1
        for key in ("times", "positions", "attitudes"):
            data[key] = [*data[key][:last:2], data[key][last]]
    return dict(laps=written)


QUESTIONS = {
    "course:open": open_text,
    "course:judge": judge,
    "course:pace": pace,
    "course:drone": drone,
    "course:random": surprise,
    "course:fly": fly_lap,
}
