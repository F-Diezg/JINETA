"""The course's frame from the autopilot's: where the lap starts.

A course is drawn in the room's own frame (x along the building, the start at
a known point and heading). PX4's estimate is in its own local frame: in
software-in-the-loop with GPS that frame starts where PX4 booted, with x
pointing to geographic north; in a motion-capture lab it is the capture
system's frame, which is set up to be the course's.

When the two differ (SITL), `StartFrame` lines them up at the start of the
lap: the drone stands at the course's start, facing the course's start
heading, so the first sample says where that is in PX4's frame. The map is a
turn about the vertical (by the heading difference) and a shift; positions,
velocities and attitudes are turned and shifted into the course's frame, body
rates are about the body's own axes and stay as they are. Only the heading is
used from PX4's attitude: PX4 and the course share the vertical (both NED).

In a lab whose frame is the course's this is not wanted: it would hide a drone
put down a few centimetres off its start. `OffboardFlight(..., align=False)`
(the default) uses PX4's frame as it is.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from jineta.core import quaternion


def yaw_of(q: npt.ArrayLike) -> float:
    """The heading [rad] of an attitude (BODY -> NED quaternion): the angle
    of the body's x axis projected on the horizontal, from north."""
    w, x, y, z = np.asarray(q, dtype=float)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass(frozen=True)
class StartFrame:
    """The map from PX4's frame to the course's, from where the lap starts in
    each: `px4_start` (a state: position and attitude in PX4's frame) and
    `course_start` (the course's start state, `Course.start_state`)."""

    px4_start: np.ndarray
    course_start: np.ndarray

    def __post_init__(self) -> None:
        turn = yaw_of(self.course_start[6:10]) - yaw_of(self.px4_start[6:10])
        object.__setattr__(self, "turn", turn)
        object.__setattr__(
            self,
            "rotation",
            quaternion.to_matrix(quaternion.from_euler(0.0, 0.0, turn)),
        )
        object.__setattr__(
            self, "turn_quaternion", quaternion.from_euler(0.0, 0.0, turn)
        )

    def __call__(self, state: npt.ArrayLike) -> np.ndarray:
        """A state (at least the rigid body's 13 numbers) in PX4's frame, in
        the course's frame (the numbers after the 13 are kept)."""
        y = np.array(state, dtype=float)
        r = self.rotation
        y[0:3] = r @ (y[0:3] - self.px4_start[0:3]) + self.course_start[0:3]
        y[3:6] = r @ y[3:6]
        y[6:10] = quaternion.multiply(self.turn_quaternion, y[6:10])
        return y
