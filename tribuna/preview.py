"""A course and a drone shown before anything flies them (phase 15).

`python -m tribuna courses/x.yaml --drone drones/y.yaml` shows a course file
as the viewer shows a training's laps: the room, the gates, the obstacles, and
the drone standing on the start, its hitbox with it (h). It is one recording
made here and never written: its one lap is the drone on its start, one
sample long, `standing` (it never flew). The files are read as a training
reads them (`taller check` says what is wrong with one), and a drone that
does not fit the course (`campo.course.check_fit`) is shown anyway, for the
eye to see where.

Phase 17: with it, the path the automatic teacher would fly (`picadero.plan`,
the drone's reach clear of everything, drawn dashed) and the lap time of its
schedule for the weakest drone the drone file's ranges draw; or why the
course is refused (the planner's words), in the recording's info (`plan`).
Planning is geometry, not a flight: nothing is simulated here.
"""

import numpy as np

from jineta.campo.course import Course
from jineta.jinete.contact import resting_height
from jineta.picadero.drone import Drone
from jineta.picadero.plan import PlanError, plan_path
from jineta.picadero.recording import Lap, Recording, drone_shape
from jineta.picadero.schedule import Budget
from jineta.picadero.teacher import teacher_schedule


def plan_words(course: Course, drone: Drone) -> tuple[np.ndarray | None, str]:
    """The teacher's path through the course for the drone (points to draw)
    and a line about it: its length and its schedule's lap time, or why the
    course is refused (no path)."""
    try:
        plan = plan_path(course, drone.profile)
    except PlanError as error:
        return None, f"refused: {error}"
    schedule = teacher_schedule(plan, Budget.of(drone))
    return plan.polyline(), (
        f"the teacher's path {plan.finish_s:.1f} m to the finish, "
        f"{schedule.finish_time:.2f} s for the weakest drawn {drone.name}"
    )


def preview(course: Course, drone: Drone) -> Recording:
    """The recording of a drone standing on a course's start, with the
    teacher's path (see the module)."""
    params, _, gear, _ = drone.profile
    state = course.start_state(resting_height(gear, params.mass))
    lap = Lap(
        course=0,
        label=f"{drone.name} on its start",
        status="standing",
        lap_time=float("nan"),
        gates=0,
        pass_times=np.full(len(course.gates), np.nan),
        clearance=float("nan"),
        crash_time=float("nan"),
        crash_point=np.full(3, np.nan),
        crash_kind="",
        times=np.zeros(1),
        positions=state[None, 0:3],
        attitudes=state[None, 6:10],
    )
    path, words = plan_words(course, drone)
    info = {"preview": True, "drone": drone.name, "plan": words}
    shape = drone_shape(drone.profile)
    return Recording(0, (course,), shape, (lap,), info, (path,))
