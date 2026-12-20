"""The automatic teacher's path (phase 16, step 1): the curve against known
curves, the path of a course through its gates, its clearance checked again
on its whole table, its repairs and its refusals."""

import numpy as np
import pytest

from jineta.campo.course import SPACING, course_from_dict, load_course
from jineta.jinete.contact import resting_height
from jineta.picadero.courses import random_course
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import (
    STEP,
    UP,
    PlanError,
    SmoothPath,
    _gaps,
    plan_path,
    stop_run,
)
from jineta.picadero.training import TRAINING_MARGIN

IRIS = load_drone("drones/iris.yaml")
X500 = load_drone("drones/x500.yaml")
FIRST = load_course("courses/first_course.yaml")


def circle(x, y, z=-1.5, yaw=0.0, radius=0.8):
    return {
        "shape": "circle",
        "center": [x, y, z],
        "yaw_deg": yaw,
        "radius": radius,
        "thickness": 0.1,
    }


def course(gates, obstacles=(), size=(20.0, 10.0, 4.0), ways=True):
    data = {
        "name": "Test",
        "time_limit": 30,
        "room": {"size": list(size)},
        "start": {"position": [2.0, 5.0], "yaw_deg": 0},
        "gates": list(gates),
        "obstacles": list(obstacles),
    }
    return course_from_dict(data, ways=ways)


def least_gap(course, plan, profile):
    """The smallest gap of the drone's reach to anything, on every point of
    the path's table (5 times finer than the plan's samples), the floor
    from where the drone first stands clear of it."""
    points = plan.path.points
    reach = profile.hitbox.reach
    gaps = [course.room.wall_clearance(points) - reach]
    gaps += [o.signed_distance(points) - reach for o in course.obstacles]
    gaps += [g.signed_distance(points) - reach for g in course.gates]
    height = -points[:, 2] - reach
    clear = np.argmax(height >= TRAINING_MARGIN)
    assert np.all(np.diff(points[: clear + 1, 2]) < 0.0)  # climbing until then
    gaps.append(course.room.clearance(points[clear:]) - reach)
    return min(np.min(g) for g in gaps)


# ---- the curve ---------------------------------------------------------------


def test_a_straight_path_is_its_length_and_has_no_curvature():
    path = SmoothPath([[0, 0, 0], [1, 0, 0], [3, 0, 0]], [1, 0, 0], [2, 0, 0])
    assert path.length == pytest.approx(3.0, abs=1e-9)
    np.testing.assert_allclose(path.s, np.linspace(0.0, 3.0, len(path.s)))
    assert path.s[1] == pytest.approx(STEP)
    np.testing.assert_allclose(path.points[:, 0], path.s, atol=1e-9)
    np.testing.assert_allclose(path.tangents, np.tile([1, 0, 0], (len(path.s), 1)))
    np.testing.assert_allclose(path.curvatures, 0.0, atol=1e-9)
    np.testing.assert_allclose(path.at(1.25), [1.25, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(path.waypoint_s(), [0.0, 1.0, 3.0], atol=1e-9)


def test_an_arc_has_its_radius_and_its_length():
    """Waypoints every 15 degrees on half a circle of radius 2 m: the spline's
    curvature is 1/R and points at the centre, its length pi R."""
    radius = 2.0
    a = np.radians(np.arange(0, 181, 15))
    waypoints = np.column_stack([radius * np.cos(a), radius * np.sin(a), 0 * a])
    path = SmoothPath(waypoints, [0, 1, 0], [0, -1, 0])
    assert path.length == pytest.approx(np.pi * radius, rel=2e-4)
    middle = slice(len(path.s) // 6, -len(path.s) // 6)
    k = path.curvatures[middle]
    np.testing.assert_allclose(np.linalg.norm(k, axis=1), 1 / radius, rtol=0.01)
    inward = -path.points[middle] / np.linalg.norm(path.points[middle], axis=1)[:, None]
    assert np.all(np.sum(k * inward, axis=1) > 0.99 / radius)
    # The tangent is the derivative of the points by arc length.
    h = path.s[1]
    np.testing.assert_allclose(
        np.diff(path.points, axis=0) / h,
        (path.tangents[1:] + path.tangents[:-1]) / 2,
        atol=1e-4,
    )


def test_the_curvature_is_the_turn_of_the_tangent_per_metre():
    """On uneven waypoints (the spline's speed 0.6 to 1.4 by its parameter),
    d2p/ds2 is still the change of the unit tangent per metre of path, and
    across it."""
    path = SmoothPath(
        [[0, 0, 0], [1, 0, -1], [1.2, 0.1, -1.0], [3, 0, -1]], UP, [0, 1, 0]
    )
    h = path.s[1]
    turn = (path.tangents[2:] - path.tangents[:-2]) / (2 * h)
    np.testing.assert_allclose(path.curvatures[1:-1], turn, atol=0.05)
    assert np.max(np.linalg.norm(path.curvatures, axis=1)) > 5.0
    np.testing.assert_allclose(
        np.sum(path.curvatures * path.tangents, axis=1), 0, atol=1e-9
    )


def test_the_floor_counts_once_the_drone_has_climbed_clear_of_it():
    """A path that climbs to 1 m and dips to 0.4 m: the take-off is not a
    gap to the floor, the dip is."""
    room = course([circle(6, 5)])
    reach = IRIS.profile.hitbox.reach
    path = SmoothPath(
        [[2, 5, -0.2], [2, 5, -1.0], [4, 5, -0.4], [6, 5, -1.5]], UP, [1, 0, 0]
    )
    floor = {g.what: g for g in _gaps(room, path, reach, TRAINING_MARGIN)}["the floor"]
    lowest = int(np.argmin(-path.points[60:, 2])) + 60
    assert floor.gap == pytest.approx(-path.points[lowest, 2] - reach, abs=SPACING)
    assert floor.s == pytest.approx(path.s[lowest], abs=SPACING)
    climbing = SmoothPath([[2, 5, -0.2], [2, 5, -1.5], [6, 5, -1.5]], UP, [1, 0, 0])
    floor = {g.what: g for g in _gaps(room, climbing, reach, TRAINING_MARGIN)}
    assert floor["the floor"].gap >= TRAINING_MARGIN + SPACING / 2 - 1e-9


def test_a_path_refuses_what_is_not_a_curve():
    with pytest.raises(ValueError, match="two waypoints"):
        SmoothPath([[0, 0, 0]], [1, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="coincide"):
        SmoothPath([[0, 0, 0], [0, 0, 0], [1, 0, 0]], [1, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="start_tangent"):
        SmoothPath([[0, 0, 0], [1, 0, 0]], [0, 0, 0], [1, 0, 0])
    with pytest.raises(ValueError, match="end_tangent"):
        SmoothPath([[0, 0, 0], [1, 0, 0]], [1, 0, 0], [1, 0])


# ---- a course's path -------------------------------------------------------------


@pytest.mark.parametrize("drone", [IRIS, X500], ids=["iris", "x500"])
def test_the_first_course_is_crossed_in_order_and_clear(drone):
    plan = plan_path(FIRST, drone.profile)
    path = plan.path
    params = drone.profile.params
    rest = resting_height(drone.profile.gear, params.mass)
    # It leaves the drone standing on its start, straight up.
    np.testing.assert_allclose(path.points[0], FIRST.start_state(rest)[0:3])
    np.testing.assert_allclose(path.tangents[0], UP, atol=1e-9)
    # Through every gate's centre, in order, along the gate's heading.
    np.testing.assert_allclose(
        path.at(plan.gate_s), [g.center for g in FIRST.gates], atol=1e-9
    )
    assert np.all(np.diff(plan.gate_s) > 0.0) and plan.finish_s < path.length
    crossed = []
    for a, b in zip(path.points[:-1], path.points[1:], strict=True):
        crossed += [i for i, g in enumerate(FIRST.gates) if g.crossing(a, b)]
    assert crossed == [0, 1, 2, 3]
    for gate, s in zip(FIRST.gates, plan.gate_s, strict=True):
        tangent = path.tangents[np.searchsorted(path.s, s)]
        assert tangent @ [np.cos(gate.yaw), np.sin(gate.yaw), 0.0] > 0.7
    # The third gate (turned 30 degrees from the way to it) is crossed
    # straighter with an entry and an exit point; nothing else is repaired.
    assert plan.entries == (0.0, 0.0, 0.125, 0.0) and plan.pushed == 0
    # It ends straight on through the last gate, its stop run long.
    last = FIRST.gates[-1]
    heading = np.array([np.cos(last.yaw), np.sin(last.yaw), 0.0])
    run = stop_run(FIRST, drone.profile.hitbox.reach, TRAINING_MARGIN)
    np.testing.assert_allclose(path.points[-1], last.center + run * heading)
    np.testing.assert_allclose(path.tangents[-1], heading, atol=1e-9)
    # Clear everywhere by the margin, checked again on the whole table.
    assert plan.clearance.gap >= TRAINING_MARGIN + SPACING / 2
    assert least_gap(FIRST, plan, drone.profile) >= TRAINING_MARGIN


def test_the_stop_run_ends_where_the_wall_comes_within_the_margin():
    """The last gate faces a wall 4 m ahead: the run is the longest multiple
    of SPACING that keeps the reach, the margin and half a SPACING from it."""
    reach = IRIS.profile.hitbox.reach
    walled = course([circle(6, 5), circle(10, 5)], size=(14.0, 10.0, 4.0))
    run = stop_run(walled, reach, TRAINING_MARGIN)
    room = 4.0 - reach - TRAINING_MARGIN - SPACING / 2
    assert run <= room < run + SPACING
    assert run == pytest.approx(SPACING * round(run / SPACING))
    assert stop_run(walled, reach, 0.5) < run


def test_a_slanted_gate_is_crossed_straight():
    """A gate turned 60 degrees from the line its neighbours make: crossed
    along that line, the drone comes too close to its frame; with an entry
    and an exit point it crosses along the gate's heading."""
    slanted = course([circle(6, 5), circle(10, 5, yaw=60.0), circle(14, 5)])
    plan = plan_path(slanted, IRIS.profile)
    assert plan.entries[0] == plan.entries[2] == 0.0 and plan.entries[1] > 0.0
    tangent = plan.path.tangents[np.searchsorted(plan.path.s, plan.gate_s[1])]
    heading = [np.cos(np.radians(60.0)), np.sin(np.radians(60.0)), 0.0]
    assert np.degrees(np.arccos(tangent @ heading)) < 5.0
    assert least_gap(slanted, plan, IRIS.profile) >= TRAINING_MARGIN
    # A gate turned 40 degrees is crossed as it is.
    assert not any(
        plan_path(
            course([circle(6, 5), circle(10, 5, yaw=40.0), circle(14, 5)]),
            IRIS.profile,
        ).entries
    )


def test_an_obstacle_beside_the_path_is_passed_with_the_margin():
    """A column 0.3 m from the straight line between two gates: the path is
    moved away from it."""
    column = {
        "shape": "cylinder",
        "base": [9.0, 5.5, 0.0],
        "radius": 0.2,
        "height": 4.0,
    }
    beside = course([circle(6, 5), circle(12, 5)], [column])
    plan = plan_path(beside, IRIS.profile)
    assert plan.pushed >= 1
    assert least_gap(beside, plan, IRIS.profile) >= TRAINING_MARGIN
    without = plan_path(course([circle(6, 5), circle(12, 5)]), IRIS.profile)
    assert without.pushed == 0


def test_obstacles_on_both_sides_are_passed_in_order():
    """Two columns on either side of the way between two gates, the farther
    one closer to it (moved away first): the waypoints added stay in the
    order the path meets them, so it goes on northwards between them."""
    columns = [
        {"shape": "cylinder", "base": [8.0, 5.55, 0.0], "radius": 0.2, "height": 4.0},
        {"shape": "cylinder", "base": [11.0, 4.5, 0.0], "radius": 0.2, "height": 4.0},
    ]
    both = course([circle(6, 5), circle(13, 5)], columns)
    plan = plan_path(both, IRIS.profile)
    assert plan.pushed >= 2
    i, j = np.searchsorted(plan.path.s, plan.gate_s)
    assert np.all(np.diff(plan.path.points[i:j, 0]) > 0.0)
    assert least_gap(both, plan, IRIS.profile) >= TRAINING_MARGIN


def test_the_gaps_are_sampled_every_spacing():
    """A rod 1 cm thick across a straight path, exactly on a sample 5 cm from
    the samples 10 cm apart: its gap is that of the drone's centre on its
    axis."""
    path = SmoothPath([[2, 5, -2], [5, 5, -2]], [1, 0, 0], [1, 0, 0])
    assert path.s[1] == pytest.approx(STEP)
    rod = {"shape": "cylinder", "base": [3.05, 5.0, 0.0], "radius": 0.01, "height": 4.0}
    reach = IRIS.profile.hitbox.reach
    gaps = {g.what: g for g in _gaps(course([circle(6, 5)], [rod]), path, reach, 0.05)}
    assert gaps["obstacles[0]"].gap == pytest.approx(-0.01 - reach, abs=1e-9)
    assert gaps["obstacles[0]"].s == pytest.approx(1.05, abs=1e-9)


def test_what_the_path_cannot_clear_is_refused_by_name():
    wall = {"shape": "box", "center": [9.0, 5.0, -2.0], "size": [0.4, 10.0, 4.0]}
    with pytest.raises(
        PlanError, match=r"obstacles\[0\]: after 30 repairs .*passes -0\.\d+ m"
    ):
        plan_path(course([circle(6, 5), circle(12, 5)], [wall]), IRIS.profile)
    with pytest.raises(PlanError, match=r"gates\[0\]: .*reach \(0\.385 m\)"):
        plan_path(course([circle(6, 5, radius=0.4)]), IRIS.profile)
    behind = {"shape": "box", "center": [10.55, 5.0, -2.0], "size": [0.2, 3.0, 4.0]}
    with pytest.raises(PlanError, match="no room past the last gate"):
        plan_path(
            course([circle(6, 5), circle(10, 5)], [behind], ways=False), IRIS.profile
        )
    crate = {"shape": "box", "center": [2.0, 5.6, -0.5], "size": [0.4, 0.4, 1.0]}
    with pytest.raises(PlanError, match=r"start.position: .*obstacles\[0\]"):
        plan_path(course([circle(6, 5)], [crate]), IRIS.profile)
    with pytest.raises(ValueError, match="margin"):
        plan_path(FIRST, IRIS.profile, margin=-0.01)


@pytest.mark.parametrize("drone", [IRIS, X500], ids=["iris", "x500"])
def test_random_courses_are_planned_and_clear(drone):
    rng = np.random.default_rng(3)
    for _ in range(12):
        drawn = random_course(rng)
        plan = plan_path(drawn, drone.profile)
        assert least_gap(drawn, plan, drone.profile) >= TRAINING_MARGIN
        np.testing.assert_allclose(
            plan.path.at(plan.gate_s), [g.center for g in drawn.gates], atol=1e-9
        )
