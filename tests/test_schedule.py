"""The automatic teacher's schedule (phase 16, step 2): the budget of a drone
file by hand, the possible accelerations against a brute-force search, and
the fastest schedule against known results: a straight line from rest to
rest (thrust-bound and tilt-bound), a climb, a circle, the drag's terminal
speed; on the first course, every step within the budget."""

import dataclasses
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import CoursePath, Gap, SmoothPath, plan_path
from jineta.picadero.schedule import Budget, Schedule, interval

IRIS = load_drone("drones/iris.yaml")
X500 = load_drone("drones/x500.yaml")
FIRST = load_course("courses/first_course.yaml")
G = np.array([0.0, 0.0, GRAVITY])


def on_path(waypoints, start, end):
    """A course path made of a curve alone (its end the finish)."""
    path = SmoothPath(np.array(waypoints, dtype=float), start, end)
    return CoursePath(path, np.array([path.length]), (0,), 0, Gap("", 1.0, 0.0))


def budget(tau, tilt_deg=45.0, rotor=(0.0, 0.0), body=(0.0, 0.0), low=0.1):
    return Budget(tau * GRAVITY, low * GRAVITY, math.radians(tilt_deg), rotor, body)


# ---- the budget ------------------------------------------------------------------


def test_the_x500s_budget_by_hand():
    """drones/x500.yaml with the narrowed ranges: the weakest drone has thrust
    coefficient x 0.95, rotor speed x 0.9, mass x 1.05; the strongest x 1.05,
    x 1.0, x 0.95; the drag x 0.5 to x 2 (the ranges' defaults)."""
    b = Budget.of(X500)
    k, w, m = 8.54858e-6, 1000.0, 2.0643
    assert b.thrust_high == pytest.approx(
        0.9 * 4 * k * 0.95 * (0.9 * w) ** 2 / (1.05 * m)
    )
    assert b.thrust_to_weight == pytest.approx(1.114, abs=5e-4)
    assert b.thrust_low == pytest.approx(0.1 * 4 * k * 1.05 * w**2 / (0.95 * m))
    assert b.max_tilt == pytest.approx(math.radians(45.0))
    hover = math.sqrt(0.95 * m * GRAVITY / (4 * k * 1.05))
    c = 8.06428e-5
    assert b.rotor_drag[0] == pytest.approx(4 * c * 0.5 * hover / (1.05 * m))
    assert b.rotor_drag[1] == pytest.approx(4 * c * 2.0 * w / (0.95 * m))
    assert b.body_drag[0] == pytest.approx(0.5 * 1.225 * 0.020643 * 0.5 / (1.05 * m))
    assert b.body_drag[1] == pytest.approx(0.5 * 1.225 * 0.020643 * 2.0 / (0.95 * m))
    assert b.drag(2.0) == pytest.approx(
        (
            2 * b.rotor_drag[0] + 4 * b.body_drag[0],
            2 * b.rotor_drag[1] + 4 * b.body_drag[1],
        )
    )
    assert Budget.of(IRIS).thrust_to_weight == pytest.approx(1.251, abs=5e-4)


def test_a_budget_refuses_a_drone_that_cannot_hover():
    with pytest.raises(ValueError, match="too weak to hover"):
        budget(0.99)
    with pytest.raises(ValueError, match="too weak to hover"):
        Budget(12.0, 10.0, 0.5)
    with pytest.raises(ValueError, match="max_tilt"):
        budget(1.2, tilt_deg=90.0)
    with pytest.raises(ValueError, match="rotor_drag"):
        budget(1.2, rotor=(0.2, 0.1))


def test_the_possible_accelerations_match_a_brute_force_search():
    """For random directions and demands, the interval of w where w t + c is
    inside the ball, above the floor of thrust and inside the cone is the
    one found by trying 80 001 values."""
    rng = np.random.default_rng(0)
    b = Budget.of(X500)
    w = np.linspace(-40.0, 40.0, 80001)
    empty = 0
    for _ in range(300):
        t = rng.normal(size=3)
        t /= np.linalg.norm(t)
        c = rng.normal(size=3) * 6.0 - G
        f = c + w[:, None] * t
        up = -f[:, 2]
        ok = (
            (np.linalg.norm(f, axis=1) <= b.thrust_high)
            & (up >= b.thrust_low)
            & (np.linalg.norm(f[:, :2], axis=1) <= np.tan(b.max_tilt) * up)
        )
        span = interval(c, t, b)
        if not ok.any():
            assert span is None
            empty += 1
            continue
        assert span == pytest.approx((w[ok].min(), w[ok].max()), abs=2e-3)
    assert 30 < empty < 270  # both kinds of case were tried
    # Straight up from rest: from (thrust_low - g) to (thrust_high - g).
    lo, hi = interval(-G, np.array([0.0, 0.0, -1.0]), b)
    assert (lo, hi) == pytest.approx((b.thrust_low - GRAVITY, b.thrust_high - GRAVITY))


# ---- schedules against known results ---------------------------------------------


@pytest.mark.parametrize(
    ("tau", "a"),
    [
        (1.25, GRAVITY * math.sqrt(1.25**2 - 1.0)),  # the thrust binds (37 deg)
        (2.0, GRAVITY * math.tan(math.radians(45.0))),  # the tilt binds
    ],
)
def test_a_straight_line_from_rest_to_rest(tau, a):
    """Level, 10 m: full acceleration a to the middle, full braking after it,
    t = 2 sqrt(L / a), the top speed sqrt(a L)."""
    plan = on_path([[0, 0, -1], [5, 0, -1], [10, 0, -1]], [1, 0, 0], [1, 0, 0])
    schedule = Schedule(plan, budget(tau))
    assert schedule.end_time == pytest.approx(2 * math.sqrt(10.0 / a), rel=2e-3)
    assert schedule.speed.max() == pytest.approx(math.sqrt(a * 10.0), rel=2e-3)
    assert schedule.speed[0] == schedule.speed[-1] == 0.0
    middle = len(schedule.speed) // 4
    assert schedule.along[middle] == pytest.approx(a, rel=1e-6)
    assert schedule.along[-middle] == pytest.approx(-a, rel=1e-6)


def test_a_climb_from_rest_to_rest():
    """Straight up 3 m: speeding up with (tau - 1) g, slowing down by letting
    gravity brake, at most g - thrust_low."""
    b = budget(1.2, low=0.2)
    up, down = b.thrust_high - GRAVITY, GRAVITY - b.thrust_low
    plan = on_path([[0, 0, -0.5], [0, 0, -2.0], [0, 0, -3.5]], [0, 0, -1], [0, 0, -1])
    top = math.sqrt(2 * 3.0 * up * down / (up + down))
    schedule = Schedule(plan, b)
    assert schedule.speed.max() == pytest.approx(top, rel=2e-3)
    assert schedule.end_time == pytest.approx(top / up + top / down, rel=2e-3)


def test_the_speed_limit_of_a_turn():
    """Three quarters of a level circle of radius 3 m: in the turn the drone
    leans to pull v^2 / R, at most what the thrust and the tilt allow, and
    flies there at that speed."""
    radius = 3.0
    a = np.radians(np.arange(0, 271, 10))
    waypoints = np.column_stack(
        [radius * np.cos(a), radius * np.sin(a), np.full_like(a, -1.5)]
    )
    plan = on_path(waypoints, [0, 1, 0], [1, 0, 0])
    for b in (budget(1.25), budget(2.0)):
        lateral = min(
            math.sqrt(b.thrust_high**2 - GRAVITY**2), GRAVITY * math.tan(b.max_tilt)
        )
        schedule = Schedule(plan, b)
        middle = len(plan.path.s) // 2
        expected = math.sqrt(lateral * radius)
        assert schedule.limit[middle] == pytest.approx(expected, rel=0.01)
        assert schedule.speed[middle] == pytest.approx(expected, rel=0.01)


def test_the_drag_sets_a_terminal_speed():
    """A level line 200 m long, the drag known exactly: the drone speeds up
    by what it can lean into less the drag, dv^2/ds = 2 (a - r v - b v^2)
    (integrated here on its own), towards the speed where the drag takes it
    all, r v + b v^2 = a = sqrt(F^2 - g^2)."""
    b = budget(1.25, rotor=(0.3, 0.3), body=(0.01, 0.01))
    plan = on_path([[0, 0, -1], [100, 0, -1], [200, 0, -1]], [1, 0, 0], [1, 0, 0])
    schedule = Schedule(plan, b)
    a = math.sqrt(b.thrust_high**2 - GRAVITY**2)
    terminal = (-0.3 + math.sqrt(0.09 + 4 * 0.01 * a)) / (2 * 0.01)
    flown = solve_ivp(
        lambda s, x: 2 * (a - 0.3 * np.sqrt(x) - 0.01 * x), (0, 100), [0.0], rtol=1e-10
    )
    middle = len(schedule.speed) // 2
    assert schedule.speed[middle] == pytest.approx(np.sqrt(flown.y[0, -1]), rel=2e-3)
    assert 0.98 * terminal < schedule.speed.max() < terminal
    # Not knowing the drag lowers the speed: the schedule must suit both.
    unsure = Schedule(plan, budget(1.25, rotor=(0.15, 0.6), body=(0.005, 0.02)))
    assert unsure.speed.max() < schedule.speed.max()


@pytest.mark.parametrize("drone", [IRIS, X500], ids=["iris", "x500"])
def test_the_first_course_within_the_budget_at_every_step(drone):
    b = Budget.of(drone)
    schedule = Schedule(plan_path(FIRST, drone.profile), b)
    path = schedule.plan.path
    assert schedule.speed[0] == schedule.speed[-1] == 0.0
    assert np.all(schedule.speed <= schedule.limit + 1e-9)
    assert np.all(np.diff(schedule.time) > 0.0)
    assert np.all(np.diff(schedule.gate_times) > 0.0)
    assert schedule.finish_time == pytest.approx(schedule.gate_times[-1])
    assert schedule.finish_time < schedule.end_time
    np.testing.assert_allclose(
        schedule.acceleration,
        schedule.along[:, None] * path.tangents
        + (schedule.speed**2)[:, None] * path.curvatures,
    )
    for i in range(len(path.s) - 1):
        v = schedule.speed[i]
        lo, hi = interval(v * v * path.curvatures[i] - G, path.tangents[i], b)
        least, most = b.drag(v)
        assert lo - 1e-9 <= schedule.along[i] + least
        assert schedule.along[i] + most <= hi + 1e-9
    # The weakest drone's lap, with ideal tracking: the X500's slower.
    assert 5.0 < Schedule(plan_path(FIRST, IRIS.profile), Budget.of(IRIS)).finish_time
    assert schedule.time_at(schedule.plan.gate_s[-1]) == pytest.approx(
        schedule.finish_time
    )


def test_the_schedule_comes_to_rest_where_it_is_told():
    """At rest from `rest` on (the teacher's stop: half its run kept as a
    buffer): braking as hard as the budget allows into it, from a line of 10
    m to rest at 6 m."""
    a = GRAVITY * math.sqrt(1.25**2 - 1.0)
    plan = on_path([[0, 0, -1], [2, 0, -1], [10, 0, -1]], [1, 0, 0], [1, 0, 0])
    plan = CoursePath(plan.path, np.array([2.0]), (0,), 0, plan.clearance)
    schedule = Schedule(plan, budget(1.25), rest=6.0)
    beyond = plan.path.s >= 6.0
    assert np.all(schedule.speed[beyond] == 0.0)
    assert schedule.end_time == pytest.approx(2 * math.sqrt(6.0 / a), rel=2e-3)
    assert schedule.time[-1] == schedule.end_time
    for wrong in (1.0, 11.0):
        with pytest.raises(ValueError, match="rest"):
            Schedule(plan, budget(1.25), rest=wrong)


def test_a_turn_tightening_fast_is_flown_no_faster_than_the_jerk_allows():
    """An S of waypoints, a small jerk: the turn's acceleration v^2 k changes
    by v^3 |dk/ds| per second, so the speed limit is at most the cube root of
    jerk / |dk/ds| at every point, and that is what binds somewhere."""
    waypoints = [[0, 0, -1], [2, 1, -1], [4, -1, -1], [6, 1, -1], [8, 0, -1]]
    plan = on_path(waypoints, [1, 0, 0], [1, 0, 0])
    jerk = 5.0
    schedule = Schedule(plan, dataclasses.replace(budget(1.25), jerk=jerk))
    change = np.linalg.norm(
        np.gradient(plan.path.curvatures, plan.path.s, axis=0), axis=1
    )
    bound = np.cbrt(jerk / change)
    assert np.all(schedule.limit <= bound + 1e-9)
    assert np.any(np.isclose(schedule.limit, bound, rtol=1e-9))
    assert Schedule(plan, budget(1.25)).finish_time < schedule.finish_time
    assert Budget.of(X500).jerk == pytest.approx(GRAVITY * 3.5)
