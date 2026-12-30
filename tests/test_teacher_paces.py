"""The automatic teacher at each drone's own pace (phase 20, step 3): what it
knows of a drone is its measured hover thrust and nothing else; every drone reads
its own schedule; the stronger fly faster and as safely; none flies slower than
before; past the finish a slow drone never speeds up again, and every drone levels
off gently enough to come to rest, whatever its motors' lag (phase 22c)."""

import dataclasses

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.escuadron.control import BatchVelocityController
from jineta.escuadron.referee import CRASHED, FINISHED
from jineta.guarnes.build import assemble, contents, recipe_from_dict
from jineta.guarnes.catalog import catalog
from jineta.picadero.drone import drone_from_dict, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.plan import plan_path
from jineta.picadero.realism import RANDOMISED_PX4_LAB
from jineta.picadero.schedule import (
    RESERVE,
    Budget,
    scheduled_thrust,
    teacher_family,
    teacher_schedule,
)
from jineta.picadero.teacher import MEASURE_SEED, AutoTeacher, teacher_lab
from jineta.picadero.training import fly
from jineta.picadero.world import realism_for

IRIS = load_drone("drones/iris.yaml")
X500 = load_drone("drones/x500.yaml")
FIRST = load_course("courses/first_course.yaml")


def lab(drone, n, error=0.03):
    realism = realism_for(drone, RANDOMISED_PX4_LAB)
    realism = dataclasses.replace(realism, hover_thrust_error=error)
    return CourseEnv(
        FIRST, n=n, realism=realism, profile=drone.profile, stop=StopAfterFinish()
    )


@pytest.fixture(scope="module")
def met():
    """A teacher that has just met 12 drawn X500s, and its environment."""
    env = lab(X500, 12)
    teacher = AutoTeacher(env)
    env.reset(seed=4)
    teacher.act()
    return env, teacher


# ---- what it knows of a drone ----------------------------------------------------


def test_every_drone_has_the_schedule_of_its_measured_thrust(met):
    """The schedule of 82.5 % of 0.9 g / h, h measured (not the true one), read
    as `Schedule` reads its own: the speeds, the accelerations and the point
    due a lead later."""
    env, teacher = met
    family = teacher_family(teacher.schedule.plan, X500.profile, X500.ranges)
    largest = 0.9 * GRAVITY / env.measured_hover_thrust
    own = family.mix(scheduled_thrust(largest, family.thrusts[0], RESERVE))
    path = teacher.schedule.plan.path
    rng = np.random.default_rng(0)
    for _ in range(20):
        i = rng.integers(0, len(path.s), 12)
        ahead = teacher.paces.ahead(i)
        speed, acceleration = teacher.paces.speed(i), teacher.paces.acceleration(i)
        for d in range(12):
            assert speed[d] == pytest.approx(own.speed[d, i[d]])
            time = own.time[d]
            due = np.searchsorted(time, time[i[d]] + teacher.lead)
            assert abs(ahead[d] - min(due, len(path.s) - 1)) <= 1
            np.testing.assert_allclose(
                acceleration[d],
                own.along[d, i[d]] * path.tangents[i[d]]
                + own.squared[d, i[d]] * path.curvatures[i[d]],
            )
    assert np.all(teacher.paces.kick == np.sum(own.time < teacher.lead, axis=1))


def test_its_loops_work_with_the_mass_the_measure_says(met):
    """The profile's rotors hold up h of their full thrust: that over g; never
    more than the drawn drones' mean (what it used before phase 20)."""
    env, teacher = met
    full = 4 * 8.54858e-6 * 1000.0**2
    masses = env.measured_hover_thrust * full / GRAVITY
    mean = AutoTeacher(lab(X500, 1, error=None)).velocity.params.mass
    assert np.any(masses > mean) and np.any(masses < mean)
    np.testing.assert_allclose(teacher.velocity.masses, np.minimum(masses, mean))


def test_a_light_drones_integral_is_not_held_for_thrust_it_was_not_asked():
    """The velocity loop commanding drones of other masses than the profile's
    (`masses`): well inside its limits, PX4's anti-windup takes nothing off
    the integral (it compares accelerations, each with its drone's mass)."""
    params, gains, _, _ = X500.profile
    masses = params.mass * np.array([0.8, 1.0, 1.2])
    loop = BatchVelocityController(
        params, gains.velocity, 0.02, 3, anti_windup=True, masses=masses
    )
    states = np.zeros((3, 13))
    states[:, 6] = 1.0
    wanted = np.tile([0.5, -0.3, 0.0], (3, 1))
    _, thrust = loop.update(wanted, np.zeros(3), states)
    expected = np.tile(gains.velocity.ki * wanted[0] * 0.02, (3, 1))
    np.testing.assert_allclose(loop.integral, expected)
    np.testing.assert_allclose(thrust, masses * GRAVITY)


def test_a_restarted_drone_is_met_again_and_only_it():
    env = lab(X500, 3)
    teacher = AutoTeacher(env)
    env.reset(seed=4)
    teacher.act()
    env.step(np.zeros((3, 4)))
    before = teacher.velocity.masses.copy(), teacher.paces.squared.copy()
    env._restart(np.array([False, True, False]))
    teacher.act()
    assert list(np.flatnonzero(teacher.velocity.masses != before[0])) == [1]
    changed = np.any(teacher.paces.squared != before[1], axis=1)
    assert list(np.flatnonzero(changed)) == [1]


def test_one_schedule_given_is_everyones():
    schedule = teacher_schedule(plan_path(FIRST, X500.profile), Budget.of(X500))
    teacher = AutoTeacher(lab(X500, 2), schedule=schedule)
    assert teacher.paces is None and teacher.schedule is schedule


# ---- past the finish --------------------------------------------------------------


def test_past_the_finish_it_brakes_from_the_speed_it_has():
    """On the path between the finish and the place of rest: a drone at half
    its schedule's speed is asked for that speed, not the schedule's, and for a
    quarter of its braking (v^2 = 2 a d to the same place); one at its
    schedule's speed or faster for the schedule's; before the finish a slow
    drone is asked to catch up."""
    env = lab(X500, 1)
    teacher = AutoTeacher(env)
    env.reset(seed=4)
    teacher.act()
    teacher.rotor_drag = teacher.body_drag = 0.0  # the braking alone
    path = teacher.schedule.plan.path

    def ask(i, share):
        teacher.progress[:] = i
        states = env.flight.states.copy()
        states[0, 0:3] = path.points[i]
        states[0, 3:6] = share * teacher.paces.speed(np.array([i])) * path.tangents[i]
        velocity, _, acceleration = teacher.commands(states)
        return velocity[0] @ path.tangents[i], acceleration[0]

    past = teacher.finish + 5
    due = teacher.paces.speed(np.array([past]))[0]
    speed, braking = ask(past, 1.0)
    assert due > 1.0 and speed == pytest.approx(due)
    faster, same = ask(past, 1.3)
    assert faster == pytest.approx(due)
    np.testing.assert_allclose(same, braking)
    half, quarter = ask(past, 0.5)
    assert half == pytest.approx(0.5 * due)
    np.testing.assert_allclose(quarter, 0.25 * braking)
    assert ask(past, -0.5)[0] == pytest.approx(0.0)
    teacher.rotor_drag = 0.3  # the drag it feeds forward: at half the speed too
    drag = ask(past, 1.0)[1] - braking
    assert np.linalg.norm(drag) > 0.1
    np.testing.assert_allclose(ask(past, 0.5)[1] - quarter, 0.5 * drag)
    teacher.rotor_drag = 0.0
    before = teacher.finish - 5
    assert ask(before, 0.5)[0] == pytest.approx(
        teacher.paces.speed(np.array([before]))[0]
    )


# ---- flying ----------------------------------------------------------------------


def test_the_stronger_fly_faster_and_no_drone_slower():
    """48 drawn X500s, the same with and without their thrust shown: nearly as
    many finish and stop (95.4 % against 96.2 % of 1024, seed 777), the mean lap
    at least 0.4 s shorter, the strongest third's at least 0.9 s; nobody more
    than 0.2 s slower."""
    laps = []
    for error in (None, 0.03):
        env = lab(X500, 48, error)
        laps.append(fly(AutoTeacher(env), env, seed=12345))
    before, after = laps
    assert np.sum(after["status"] == FINISHED) >= 45
    both = (before["status"] == FINISHED) & (after["status"] == FINISHED)
    gained = (before["lap_time"] - after["lap_time"])[both]
    assert np.mean(gained) > 0.4
    assert np.mean(np.sort(gained)[-16:]) > 0.9
    assert np.min(gained) > -0.2


def test_the_drawn_iris_stop_without_touching_the_wall():
    """Phase 16's teacher crashed 6 % of the drawn Iris after the finish: they
    braked early, sped up again and hit the wall behind the last gate."""
    env = lab(IRIS, 96)
    lap = fly(AutoTeacher(env), env, seed=777)
    assert not np.any((lap["status"] == CRASHED) & lap["crossed"])
    assert np.mean(lap["status"] == FINISHED) >= 0.96


def rates_asked(teacher, env, monkeypatch):
    """The body rates of the teacher's command for drones tilted 5 degrees in roll
    and pitch and turned 5 in yaw from what its velocity loop asks for."""
    small = np.radians(5.0) / 2.0
    states = np.zeros((env.n, 13))
    states[:, 6:10] = [1.0, small, small, small]
    states[:, 6:10] /= np.linalg.norm(states[:, 6:10], axis=1)[:, None]
    level = np.tile([1.0, 0.0, 0.0, 0.0], (env.n, 1))
    asked = {}
    monkeypatch.setattr(env.estimator, "estimate", states)
    monkeypatch.setattr(teacher, "commands", lambda states: (None, None, None))
    monkeypatch.setattr(
        teacher.velocity, "update", lambda *_: (level, np.full(env.n, 20.0))
    )
    monkeypatch.setattr(
        type(env.limits), "actions", lambda self, thrust, rates: asked.update(r=rates)
    )
    env.episode_steps[:] = 1  # none of them has just restarted
    teacher.act()
    return asked["r"]


@pytest.mark.parametrize("error, softer", [(0.03, 2.0 / 3.0), (None, 1.0)])
def test_it_levels_off_more_gently_after_the_finish(error, softer, monkeypatch):
    """Two thirds of the drone's gain in roll and pitch from the finish on, all of it
    before and in yaw; the teacher that knows no thrust stays as it was."""
    env = lab(X500, 3, error=error)
    teacher = AutoTeacher(env)
    env.reset(seed=4)
    teacher.act()
    teacher.progress[:] = [teacher.finish - 1, teacher.finish, teacher.finish + 40]
    before, at, after = rates_asked(teacher, env, monkeypatch)
    kp = X500.profile.gains.attitude.kp
    np.testing.assert_allclose(before / kp, before[0] / kp[0], rtol=1e-9)
    np.testing.assert_allclose(at / before, [softer, softer, 1.0])
    np.testing.assert_allclose(after, at)


def test_drones_of_slow_motors_come_to_rest():
    """The hangar's 10 inch, its motors' lag 99 ms and up to twice that in the drawn
    ones: of 256, seven never stopped after the finish; now every one does."""
    made = assemble(recipe_from_dict(catalog().builds["10 inch"]))
    drone = drone_from_dict(contents(made, "10 inch"))
    env = CourseEnv(
        FIRST, n=256, realism=teacher_lab(drone), profile=drone.profile,
        stop=StopAfterFinish(),
    )  # fmt: skip
    laps = fly(AutoTeacher(env), env, seed=MEASURE_SEED)
    crossed = laps["crossed"]
    assert np.sum(crossed) >= 250
    assert np.all(laps["status"][crossed] == FINISHED)
