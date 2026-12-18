"""A course and a drone shown before anything flies them (phase 15).

`python -m tribuna courses/x.yaml --drone drones/y.yaml` shows a course file
as the viewer shows a training's laps: the room, the gates, the obstacles, and
the drone standing on the start, its hitbox with it (h). It is one recording
made here and never written: its one lap is the drone on its start, one
sample long, `standing` (it never flew). The files are read as a training
reads them (`taller check` says what is wrong with one), and a drone that
does not fit the course (`campo.course.check_fit`) is shown anyway, for the
eye to see where.
"""

import numpy as np

from jineta.campo.course import Course
from jineta.jinete.contact import resting_height
from jineta.picadero.drone import Drone
from jineta.picadero.recording import Lap, Recording, drone_shape


def preview(course: Course, drone: Drone) -> Recording:
    """The recording of a drone standing on a course's start."""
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
    info = {"preview": True, "drone": drone.name}
    return Recording(0, (course,), drone_shape(drone.profile), (lap,), info)
