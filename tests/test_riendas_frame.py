"""The course's frame from PX4's (riendas.frame): the start maps onto the
course's start; positions, velocities and attitudes are turned by the heading
difference and shifted; body rates and the numbers after the rigid body's 13
are kept."""

import numpy as np
import pytest

from jineta.core import quaternion
from riendas.frame import StartFrame, yaw_of


def state(position, yaw, velocity=(0.0, 0.0, 0.0), roll=0.0, pitch=0.0):
    y = np.zeros(17)
    y[0:3] = position
    y[3:6] = velocity
    y[6:10] = quaternion.from_euler(roll, pitch, yaw)
    y[10:13] = [0.3, -0.2, 0.1]
    y[13:17] = [800.0, 801.0, 802.0, 803.0]  # rotor speeds (motor lag)
    return y


@pytest.mark.parametrize("yaw", [0.0, 0.7, -2.5, np.pi - 0.01])
def test_yaw_of_a_tilted_attitude(yaw):
    q = quaternion.from_euler(0.4, -0.3, yaw)
    assert yaw_of(q) == pytest.approx(yaw, abs=1e-12)


def test_the_start_maps_onto_the_courses_start():
    px4 = state([0.02, -0.01, -0.009], yaw=1.2)  # SITL: near its origin
    course = state([1.5, 5.0, -0.054], yaw=0.0)
    frame = StartFrame(px4, course)
    np.testing.assert_allclose(frame(px4)[0:10], course[0:10], atol=1e-12)


def test_a_turn_and_a_shift():
    # PX4's x axis points 90 deg to the right of the course's: a move north
    # in PX4's frame is a move along the course's -y... no: PX4 heading 0 is
    # course heading 90 deg, so PX4's north is the course's east (+y).
    px4_start = state([0.0, 0.0, 0.0], yaw=0.0)
    course_start = state([1.5, 5.0, -0.054], yaw=np.pi / 2)
    frame = StartFrame(px4_start, course_start)
    moved = state([2.0, 0.0, -1.0], yaw=0.0, velocity=[3.0, 0.0, -0.5])
    mapped = frame(moved)
    np.testing.assert_allclose(mapped[0:3], [1.5, 7.0, -1.054], atol=1e-12)
    np.testing.assert_allclose(mapped[3:6], [0.0, 3.0, -0.5], atol=1e-12)
    assert yaw_of(mapped[6:10]) == pytest.approx(np.pi / 2, abs=1e-12)
    np.testing.assert_array_equal(mapped[10:17], moved[10:17])


def test_tilt_is_kept_and_the_attitude_stays_a_rotation():
    frame = StartFrame(state([0, 0, 0], yaw=0.5), state([1, 1, 0], yaw=-1.0))
    tilted = state([0, 0, -1], yaw=0.9, roll=0.4, pitch=-0.2)
    mapped = frame(tilted)
    roll, pitch, yaw = quaternion.to_euler(mapped[6:10])
    assert (roll, pitch) == pytest.approx((0.4, -0.2), abs=1e-12)
    assert yaw == pytest.approx(0.9 - 1.5, abs=1e-12)
    assert np.linalg.norm(mapped[6:10]) == pytest.approx(1.0, abs=1e-15)
    # The body's z axis in the course's frame is PX4's turned about the
    # vertical: its vertical component is unchanged.
    r_px4 = quaternion.to_matrix(tilted[6:10])
    r_course = quaternion.to_matrix(mapped[6:10])
    assert r_course[2, 2] == pytest.approx(r_px4[2, 2], abs=1e-12)
