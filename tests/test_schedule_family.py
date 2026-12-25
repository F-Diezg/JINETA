"""A path timed for each drone (phase 20, step 2): the thrusts of the weakest
and the strongest by hand, the reserve, and a drone's schedule mixed from its
two neighbours: a schedule still (its speeds and its times agree, within the
budget of its thrust at every point), hardly slower than the drone's own
fastest, and the neighbours' own at their thrusts."""

import dataclasses
import math

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import plan_path
from jineta.picadero.randomization import NONE
from jineta.picadero.schedule import (
    RESERVE,
    Budget,
    ScheduleFamily,
    interval,
    scheduled_thrust,
    teacher_family,
    teacher_schedule,
    thrust_span,
)

IRIS = load_drone("drones/iris.yaml")
X500 = load_drone("drones/x500.yaml")
FIRST = load_course("courses/first_course.yaml")
G = np.array([0.0, 0.0, GRAVITY])
BETWEEN = np.linspace(0.0, 1.0, 10)[1:-1]


@pytest.fixture(scope="module", params=[X500, IRIS], ids=["x500", "iris"])
def timed(request):
    drone = request.param
    plan = plan_path(FIRST, drone.profile)
    family = teacher_family(plan, drone.profile, drone.ranges)
    low, high = family.thrusts[[0, -1]]
    thrusts = low + BETWEEN * (high - low)
    return drone, plan, family, thrusts, family.mix(thrusts)


def test_the_weakest_and_the_strongest_x500_by_hand():
    """0.9 of the full thrust of four rotors of k w^2: the weakest k x 0.95,
    w x 0.9, m x 1.05; the strongest k x 1.05, w x 1, m x 0.95."""
    full = 0.9 * 4 * 8.54858e-6 * 1000.0**2 / 2.0643
    weakest, strongest = thrust_span(X500.profile, X500.ranges)
    assert weakest == pytest.approx(full * 0.95 * 0.81 / 1.05)
    assert strongest == pytest.approx(full * 1.05 / 0.95)
    assert weakest == pytest.approx(Budget.of(X500).thrust_high, rel=1e-12)


def test_the_reserve_never_slows_a_drone_below_the_weakest():
    thrusts = scheduled_thrust([11.0, 12.0, 16.0], weakest=11.0, reserve=0.15)
    np.testing.assert_allclose(thrusts, [11.0, 11.0, 0.85 * 16.0])


def test_a_family_goes_from_the_weakest_to_the_strongest_less_the_reserve(timed):
    drone, plan, family, _, _ = timed
    weakest, strongest = thrust_span(drone.profile, drone.ranges)
    assert family.thrusts[0] == pytest.approx(weakest, rel=1e-12)
    assert family.thrusts[-1] == pytest.approx((1.0 - RESERVE) * strongest)
    today = teacher_schedule(plan, Budget.of(drone))
    np.testing.assert_array_equal(family.schedules[0].speed, today.speed)
    laps = [s.finish_time for s in family.schedules]
    assert np.all(np.diff(laps) < 0.0)  # more thrust, less time


def test_at_a_familys_own_thrusts_and_beyond_it_is_that_schedule(timed):
    _, _, family, _, _ = timed
    asked = [0.5 * family.thrusts[0], *family.thrusts, 2.0 * family.thrusts[-1]]
    own = family.mix(np.array(asked))
    for row, k in enumerate([0, *range(len(family.thrusts)), -1]):
        schedule = family.schedules[k]
        np.testing.assert_allclose(own.speed[row], schedule.speed, atol=1e-12)
        np.testing.assert_allclose(own.time[row], schedule.time, atol=1e-9)
        np.testing.assert_allclose(own.along[row], schedule.along, atol=1e-12)
        assert own.finish_times[row] == pytest.approx(schedule.finish_time)


def test_a_mixture_is_a_schedule_its_drone_can_fly(timed):
    """Its speeds change as its accelerations say (v^2 by 2 u ds), and at every
    point, at its speed and whatever the drag, its acceleration is one that
    the budget of its thrust allows (within 0.01 m/s^2: the rotors' drag)."""
    drone, plan, _, thrusts, mixed = timed
    path = plan.path
    np.testing.assert_allclose(
        np.diff(mixed.squared, axis=1),
        2.0 * mixed.along[:, :-1] * np.diff(path.s),
        atol=1e-9,
    )
    for row, thrust in enumerate(thrusts):
        budget = dataclasses.replace(Budget.of(drone), thrust_high=float(thrust))
        for i in range(0, len(path.s) - 1, 7):
            x, u = mixed.squared[row, i], mixed.along[row, i]
            span = interval(x * path.curvatures[i] - G, path.tangents[i], budget)
            least, most = budget.drag(math.sqrt(x))
            assert span[0] - least - 0.01 <= u <= span[1] - most + 0.01


def test_a_mixture_is_hardly_slower_than_the_drones_own_fastest(timed):
    drone, plan, _, thrusts, mixed = timed
    some = [0, 3, 7]
    for thrust, lap in zip(thrusts[some], mixed.finish_times[some], strict=True):
        budget = dataclasses.replace(Budget.of(drone), thrust_high=float(thrust))
        fastest = teacher_schedule(plan, budget).finish_time
        assert fastest <= lap <= 1.005 * fastest


def test_a_drone_of_known_numbers_has_one_schedule():
    """Nothing drawn (the strongest is the weakest): the reserve has nothing
    to take from, and the drone flies what it always flew."""
    plan = plan_path(FIRST, X500.profile)
    family = teacher_family(plan, X500.profile, NONE)
    assert len(family.schedules) == 1
    today = teacher_schedule(plan, Budget.drawn(X500.profile, NONE))
    np.testing.assert_array_equal(family.mix([20.0]).speed[0], today.speed)


def test_a_family_refuses_what_is_not_one(timed):
    drone, plan, family, _, _ = timed
    first, second = family.schedules[:2]
    with pytest.raises(ValueError, match="at least one"):
        ScheduleFamily(())
    with pytest.raises(ValueError, match="must grow"):
        ScheduleFamily((second, first))
    other = plan_path(FIRST, drone.profile)
    with pytest.raises(ValueError, match="one path"):
        ScheduleFamily((first, teacher_schedule(other, second.budget)))
    for wrong in ({"reserve": 1.0}, {"reserve": -0.1}, {"levels": 1}):
        with pytest.raises(ValueError, match=next(iter(wrong))):
            teacher_family(plan, drone.profile, drone.ranges, **wrong)
