"""The automatic teacher (phase 16, step 3): its means by hand, its headings,
the take-off from rest, the reset per drone, and its flights on its own: a
straight course with the nominal drone, the corners of the X500's ranges it
does not know, and drawn X500s on the first course."""

import dataclasses

import numpy as np
import pytest

from jineta.campo.course import course_from_dict, load_course
from jineta.escuadron.referee import FINISHED
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.randomization import NARROWED, NONE, Randomization
from jineta.picadero.realism import IDEAL, RANDOMISED_PX4_LAB
from jineta.picadero.teacher import AutoTeacher, _mean, headings, thrust_per_mass
from jineta.picadero.training import fly
from jineta.picadero.world import realism_for

IRIS = load_drone("drones/iris.yaml")
X500 = load_drone("drones/x500.yaml")
FIRST = load_course("courses/first_course.yaml")
NOMINAL = dict(
    mass=(1.0, 1.0),
    inertia=(1.0, 1.0),
    thrust_coefficient=(1.0, 1.0),
    max_rotor_speed=(1.0, 1.0),
    moment_constant=(1.0, 1.0),
    rotor_drag=(1.0, 1.0),
    body_drag=(1.0, 1.0),
    motor_time_constant=(1.0, 1.0),
    latency=(0.0175, 0.0175),
    rate_loop=(1.0, 1.0),
)


def corner(**changes) -> Randomization:
    """Every drawn drone the same: the nominal one with these factors."""
    return Randomization(**{**NOMINAL, **{k: (v, v) for k, v in changes.items()}})


def lab_env(drone, course, n, ranges=None):
    realism = realism_for(drone, RANDOMISED_PX4_LAB)
    if ranges is not None:
        realism = dataclasses.replace(realism, randomization=ranges)
    return CourseEnv(course, n=n, realism=realism, profile=drone.profile)


def straight():
    data = {
        "name": "Straight",
        "time_limit": 30,
        "room": {"size": [16.0, 10.0, 4.0]},
        "start": {"position": [2.0, 5.0], "yaw_deg": 0},
        "gates": [
            {
                "shape": "circle",
                "center": [7.0, 5.0, -1.5],
                "yaw_deg": 0,
                "radius": 0.8,
                "thickness": 0.1,
            },
            {
                "shape": "circle",
                "center": [11.0, 5.0, -1.5],
                "yaw_deg": 0,
                "radius": 0.8,
                "thickness": 0.1,
            },
        ],
    }
    return course_from_dict(data)


# ---- what it knows of the drawn drones -------------------------------------------


def test_the_means_of_the_ranges_by_hand():
    assert _mean(NARROWED, "mass") == pytest.approx(1.0)
    # Uniform in the logarithm on [0.5, 2]: (2 - 0.5) / ln 4.
    assert _mean(NARROWED, "rotor_drag") == pytest.approx(1.5 / np.log(4.0))
    assert _mean(NONE, "rotor_drag") == 1.0
    # E[k] E[w^2] / E[m]: the rotor speed uniform on [0.9, 1].
    assert thrust_per_mass(NARROWED) == pytest.approx((0.81 + 0.9 + 1.0) / 3.0)
    assert thrust_per_mass(NONE) == 1.0
    two = corner(mass=1.05, thrust_coefficient=0.95, max_rotor_speed=0.9)
    assert thrust_per_mass(two) == pytest.approx(0.95 * 0.81 / 1.05)


def test_the_nose_follows_the_path_where_it_is_not_steep():
    """Straight up, then north, then turning through west and on past south:
    the climb takes the first heading, the turn is unwrapped (no jump at
    -pi)."""
    up = np.tile([0.0, 0.0, -1.0], (3, 1))
    a = np.radians([0.0, 90.0, 170.0, 190.0, 260.0])
    flat = np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
    yaw = headings(np.vstack([up, flat]), start_yaw=1.0)
    np.testing.assert_allclose(yaw[:4], 0.0, atol=1e-12)
    np.testing.assert_allclose(yaw[3:], a, atol=1e-12)
    np.testing.assert_allclose(headings(up, start_yaw=0.7), 0.7)


# ---- flying ----------------------------------------------------------------------


def test_the_nominal_drone_flies_a_straight_course_on_its_schedule():
    """Two gates in a line, the nominal Iris without realism: it finishes
    within 10 % of its schedule (6 % behind it: it lags at the take-off),
    never more than 20 cm from the path (18 cm, levelling off the climb)."""
    env = CourseEnv(straight(), n=1, realism=IDEAL, profile=IRIS.profile)
    teacher = AutoTeacher(env)
    lap = fly(teacher, env, seed=0, record=True)
    assert lap["status"][0] == FINISHED
    assert lap["lap_time"][0] == pytest.approx(teacher.schedule.finish_time, rel=0.1)
    path = teacher.schedule.plan.path.points
    track = lap["flights"][0]["states"][:, 0:3]
    off = [np.min(np.linalg.norm(path - p, axis=1)) for p in track]
    assert max(off) < 0.2
    assert teacher.lead == pytest.approx(1.0 / IRIS.profile.gains.attitude.kp[0])


def test_a_weak_drone_takes_off_from_rest():
    """A drone with 73 % of the profile's thrust per unit mass, the teacher
    expecting 90 %: its feed-forward alone leaves it on the floor; the speed
    of the schedule's first lag time lifts it."""
    weak = corner(mass=1.05, thrust_coefficient=0.95, max_rotor_speed=0.9)
    env = lab_env(X500, FIRST, 1, weak)
    heights = []
    for kick in (True, False):
        teacher = AutoTeacher(env, ranges=X500.ranges)
        if not kick:
            teacher.kick = 0
        env.reset(seed=0)
        for _ in range(150):  # 3 s
            env.step(teacher.act())
        heights.append(-env.flight.states[0, 2])
    assert heights[0] > 1.0
    assert heights[1] < 0.25


def test_every_drone_starts_its_progress_and_loops_again():
    env = lab_env(X500, FIRST, 2)
    teacher = AutoTeacher(env)
    env.reset(seed=0)
    for _ in range(60):
        env.step(teacher.act())
    assert np.all(teacher.progress > 0)
    teacher.velocity.integral[:] = 0.1
    env._restart(np.array([False, True]))  # drone 1 back on its start
    teacher.act()
    assert teacher.progress[0] > 50 and teacher.progress[1] <= 5
    assert np.all(np.abs(teacher.velocity.integral[0] - 0.1) < 0.05)
    assert np.all(np.abs(teacher.velocity.integral[1]) < 0.05)


@pytest.mark.parametrize(
    "drawn",
    [
        corner(mass=0.95, thrust_coefficient=1.05, rotor_drag=0.5, body_drag=0.5),
        corner(
            inertia=1.2,
            motor_time_constant=2.0,
            latency=0.03,
            rate_loop=0.8,
            moment_constant=0.8,
        ),
    ],
    ids=["strongest", "slowest"],
)
def test_corners_of_the_x500s_ranges_it_does_not_know(drawn):
    """The X500 with the strongest thrust and least drag, and with the slowest
    response (inertia, motor lag, latency, PX4's loop all at their worst),
    the teacher knowing only the ranges: both finish the first course."""
    env = lab_env(X500, FIRST, 1, drawn)
    lap = fly(AutoTeacher(env, ranges=X500.ranges), env, seed=3)
    assert lap["status"][0] == FINISHED
    assert lap["clearance"][0] > 0.2


def test_drawn_x500s_on_the_first_course():
    """32 X500s drawn from its file's ranges over PX4's loop: all finish, near
    the schedule of the weakest (6.5 s; the stronger ones faster)."""
    env = lab_env(X500, FIRST, 32)
    teacher = AutoTeacher(env)
    lap = fly(teacher, env, seed=12345)
    assert np.mean(lap["status"] == FINISHED) >= 31 / 32
    done = lap["status"] == FINISHED
    assert np.mean(lap["lap_time"][done]) == pytest.approx(
        teacher.schedule.finish_time, rel=0.05
    )


@pytest.mark.parametrize("drone", [IRIS, X500], ids=["iris", "x500"])
def test_the_teacher_stops_after_the_finish(drone):
    """With the stop (`StopAfterFinish`): it comes to rest half way down its
    stop run, the other half kept for the drones that brake worse; drawn
    drones finish and stop, and none goes past the end of the run."""
    env = CourseEnv(
        FIRST,
        n=16,
        realism=realism_for(drone, RANDOMISED_PX4_LAB),
        profile=drone.profile,
        stop=StopAfterFinish(),
    )
    teacher = AutoTeacher(env)
    plan = teacher.schedule.plan
    rest = plan.finish_s + (plan.path.length - plan.finish_s) / 2
    assert teacher.schedule.time_at(rest) == pytest.approx(
        teacher.schedule.end_time, abs=0.05
    )
    lap = fly(teacher, env, seed=12345)
    assert np.mean(lap["status"] == FINISHED) >= 15 / 16


def test_progress_never_goes_back_and_the_loop_is_px4s():
    """A drone found behind its progress keeps it (the path could come back
    near itself); the velocity loop has PX4's anti-windup."""
    env = CourseEnv(straight(), n=1, realism=IDEAL, profile=IRIS.profile)
    teacher = AutoTeacher(env)
    assert teacher.velocity.anti_windup
    env.reset(seed=0)
    teacher.progress[:] = 300
    states = env.flight.states.copy()
    states[0, 0:3] = teacher.points[200]
    teacher.commands(states)
    assert teacher.progress[0] == 300
    states[0, 0:3] = teacher.points[340]
    teacher.commands(states)
    assert teacher.progress[0] == 340
