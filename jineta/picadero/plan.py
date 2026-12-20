"""The automatic teacher's plan (phase 16), part one: a path through a course.

The teacher of phase 16 flies any drone through any course with nothing tuned
by hand. It starts from a path: a smooth curve from the drone standing on its
start, through the centre of every gate in order, and on past the last gate as
far as the room allows, so that a drone can cross the finish fast and still
stop (loose end 71). Later parts time the path from the drone's limits and
follow it with the drone's own gains.

The curve. A cubic spline: between two consecutive waypoints a cubic
polynomial in each coordinate, the pieces joined so that position, velocity
and acceleration have no jump (C2). A drone follows the curve's acceleration,
and its acceleration is the tilt of its thrust: a jump in it would be a jump
in attitude, which no drone can fly. The spline is parametrised by chord
length (the parameter grows by the straight distance from one waypoint to the
next), which keeps it from looping where waypoints are unevenly spaced. It
leaves the start straight up (the drone stands on the floor) and ends along
the last gate's heading. It is tabulated by arc length s (the distance along
the curve), the variable the later parts use: at every s its point, its unit
tangent t and its curvature vector d2p/ds2 (pointing to the inside of the
turn, of length 1/R for a turn of radius R).

The check. Along the path, every `SPACING` (5 cm, as the course checks of
phase 15), the drone is a sphere of radius `Hitbox.reach` about its centre of
mass: whatever its attitude, it holds the whole hitbox. Its gap to the walls,
the ceiling, the floor (once it has climbed clear of it), every obstacle and
every gate's frame must be at least the training's margin (5 cm,
`TRAINING_MARGIN`), plus half the spacing: a signed distance changes by no
more than the distance moved, and every point of the path is within half a
spacing of a sample, so the margin holds everywhere, not only at the samples
(as the course checks: on the safe side, never an overlap let through). A
sphere is cautious: a flat drone could pass closer level (loose end 73).

The repairs, one at a time, the worst gap first:
  - a gate's frame too close where the path crosses that gate: it crosses
    too slanted, so an entry and an exit point are added before and after
    the gate's centre along its heading, a quarter, then half, then all of
    `CLEAR_WAY` (the 0.5 m in front of and behind every opening that the
    course checks keep clear), straightening the crossing (the last gate
    gets no exit point: the path already leaves it along its heading, on to
    the end of its stop run);
  - anything else (an obstacle, a wall, the ceiling, the floor, a frame the
    path passes by): a waypoint is added where the gap is smallest, moved
    away from what is too close (along the gradient of its signed distance)
    by what is missing plus `SPACING`.
After `MAX_REPAIRS` a `PlanError` says what the path cannot clear and where.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

from jineta.campo.course import CLEAR_WAY, SPACING, Course
from jineta.jinete.contact import resting_height
from jineta.jinete.profiles import MultirotorProfile
from jineta.picadero.training import TRAINING_MARGIN

UP = np.array([0.0, 0.0, -1.0])  # NED: up is -z
STEP = 0.01  # spacing of the path's table in arc length [m]
DRAWN = 0.05  # spacing of the points a viewer draws the path with [m] (phase 17)
ENTRY_STEPS = (0.25, 0.5, 1.0)  # entry and exit points tried, x CLEAR_WAY
MAX_REPAIRS = 30  # repairs tried before a course is refused


class PlanError(ValueError):
    """A course the teacher cannot plan a path through; the message says why."""


@dataclass(frozen=True)
class SmoothPath:
    """A C2 cubic spline through `waypoints` (m, 3) NED [m] by chord length,
    leaving the first along `start_tangent` and reaching the last along
    `end_tangent`, tabulated every `STEP` of arc length: `s` (k,), `points`
    (k, 3), `tangents` (k, 3, unit) and `curvatures` (k, 3, d2p/ds2 [1/m])."""

    waypoints: np.ndarray
    start_tangent: npt.ArrayLike
    end_tangent: npt.ArrayLike
    spline: CubicSpline = field(init=False, repr=False)
    knots: np.ndarray = field(init=False, repr=False)
    s: np.ndarray = field(init=False, repr=False)
    points: np.ndarray = field(init=False, repr=False)
    tangents: np.ndarray = field(init=False, repr=False)
    curvatures: np.ndarray = field(init=False, repr=False)
    _arc: np.ndarray = field(init=False, repr=False)  # arc length at _u
    _u: np.ndarray = field(init=False, repr=False)  # the spline's parameter

    def __post_init__(self) -> None:
        waypoints = np.array(self.waypoints, dtype=float)
        if waypoints.ndim != 2 or waypoints.shape[1] != 3 or len(waypoints) < 2:
            raise ValueError("a path needs at least two waypoints (m, 3)")
        chords = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        if np.any(chords <= 0.0):
            raise ValueError("two consecutive waypoints of a path coincide")
        ends = []
        for name in ("start_tangent", "end_tangent"):
            tangent = np.array(getattr(self, name), dtype=float)
            size = np.linalg.norm(tangent)
            if tangent.shape != (3,) or not size > 0.0:
                raise ValueError(f"{name} must be a non-zero vector (3,)")
            ends.append(tangent / size)
        knots = np.concatenate([[0.0], np.cumsum(chords)])
        # By chord length the curve's speed is close to 1 everywhere, so a unit
        # derivative at the ends is a tangent of the right size.
        spline = CubicSpline(knots, waypoints, bc_type=((1, ends[0]), (1, ends[1])))
        # Arc length: the speed |dp/du| integrated (trapezoids, fine enough
        # that the error is far below STEP), then the table resampled evenly.
        u = np.linspace(0.0, knots[-1], 4 * int(np.ceil(knots[-1] / STEP)) + 1)
        speed = np.linalg.norm(spline(u, 1), axis=1)
        arc = np.concatenate(
            [[0.0], np.cumsum((speed[1:] + speed[:-1]) / 2.0 * np.diff(u))]
        )
        s = np.linspace(0.0, arc[-1], int(np.ceil(arc[-1] / STEP)) + 1)
        u_of_s = np.interp(s, arc, u)
        velocity = spline(u_of_s, 1)
        size = np.linalg.norm(velocity, axis=1)
        tangents = velocity / size[:, None]
        # d2p/ds2: the part of d2p/du2 across the tangent, over the speed squared.
        second = spline(u_of_s, 2)
        across = second - tangents * np.sum(second * tangents, axis=1)[:, None]
        for name, value in (
            ("waypoints", waypoints),
            ("knots", knots),
            ("s", s),
            ("points", spline(u_of_s)),
            ("tangents", tangents),
            ("curvatures", across / (size**2)[:, None]),
            ("_arc", arc),
            ("_u", u),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)
        object.__setattr__(self, "spline", spline)

    @property
    def length(self) -> float:
        return float(self.s[-1])

    def waypoint_s(self) -> np.ndarray:
        """The arc length at every waypoint (m,)."""
        return np.interp(self.knots, self._u, self._arc)

    def at(self, s: npt.ArrayLike) -> np.ndarray:
        """Points (..., 3) at arc lengths s, within [0, length]."""
        return self.spline(np.interp(s, self._arc, self._u))


@dataclass(frozen=True)
class Gap:
    """The smallest gap [m] between the drone (its reach) and something, `what`
    (as course files name it), at `s` metres along the path: at the samples,
    so between them it may be up to half a SPACING less."""

    what: str
    gap: float
    s: float


@dataclass(frozen=True)
class CoursePath:
    """A course's path for a drone: the curve, the arc length at every gate's
    centre `gate_s` and at the end of the stop run (`path.length`), the entry
    and exit distance used at every gate [m], how many waypoints were added
    to clear something, and the smallest gap left (`clearance`)."""

    path: SmoothPath
    gate_s: np.ndarray
    entries: tuple[float, ...]
    pushed: int
    clearance: Gap

    @property
    def finish_s(self) -> float:
        """Arc length of the finish: the last gate's centre [m]."""
        return float(self.gate_s[-1])

    def polyline(self, spacing: float = DRAWN) -> np.ndarray:
        """Points (k, 3) along the whole path, `spacing` apart in arc length
        and both ends included: the path as a viewer draws it (phase 17)."""
        if not spacing > 0.0:
            raise ValueError("spacing must be > 0")
        length = self.path.length
        count = max(int(np.ceil(length / spacing)), 1)
        return self.path.at(np.linspace(0.0, length, count + 1))


def _heading(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw), np.sin(yaw), 0.0])


def _distances(course: Course) -> dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Signed distances of everything the drone must keep clear of, by name;
    the room twice: with and without its floor."""
    things: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "a wall or the ceiling": course.room.wall_clearance,
        "the floor": course.room.clearance,
    }
    for j, obstacle in enumerate(course.obstacles):
        things[f"obstacles[{j}]"] = obstacle.signed_distance
    for j, gate in enumerate(course.gates):
        things[f"gates[{j}]'s frame"] = gate.signed_distance
    return things


def _gaps(course: Course, path: SmoothPath, reach: float, margin: float) -> list[Gap]:
    """The smallest gap to everything along the path, sampled every SPACING.
    The floor counts once the drone has climbed clear of it (as far above it
    as everything else must be): it takes off from it."""
    every = max(1, round(SPACING / STEP))
    s = np.append(path.s[::every], path.s[-1])
    points = path.at(s)
    gaps = []
    for what, distance in _distances(course).items():
        values = np.asarray(distance(points), dtype=float) - reach
        if what == "the floor":
            clear = np.flatnonzero(-points[:, 2] - reach >= margin + SPACING / 2)
            if not len(clear):
                gaps.append(Gap(what, float(np.min(values)), float(s[-1])))
                continue
            values = values[clear[0] :]
            s_from = s[clear[0] :]
        else:
            s_from = s
        i = int(np.argmin(values))
        gaps.append(Gap(what, float(values[i]), float(s_from[i])))
    return gaps


def _gradient(
    distance: Callable[[np.ndarray], np.ndarray], p: np.ndarray
) -> np.ndarray:
    """The unit gradient of a signed distance at p: away from what it measures."""
    h = 1e-4
    steps = np.eye(3) * h
    g = (np.asarray(distance(p + steps)) - np.asarray(distance(p - steps))) / (2 * h)
    size = np.linalg.norm(g)
    if not size > 0.0:
        raise PlanError("cannot tell which way is away from an obstacle")
    return g / size


def stop_run(course: Course, reach: float, margin: float) -> float:
    """How far past the last gate's centre, straight along its heading, the
    drone keeps `margin` from everything [m] (a multiple of SPACING; the
    samples keep half a SPACING more, as the path's)."""
    gate = course.gates[-1]
    heading = _heading(gate.yaw)
    longest = float(np.linalg.norm(course.room.size))
    d = np.arange(1, int(longest / SPACING) + 1) * SPACING
    points = gate.center + d[:, None] * heading
    gaps = np.min(
        [np.asarray(f(points)) - reach for f in _distances(course).values()], axis=0
    )
    blocked = np.flatnonzero(gaps < margin + SPACING / 2.0)
    count = blocked[0] if len(blocked) else len(d)
    return float(count * SPACING)


def plan_path(
    course: Course, profile: MultirotorProfile, margin: float = TRAINING_MARGIN
) -> CoursePath:
    """The path of a drone (`profile`) through a course (see the module), or
    a PlanError that says what it cannot clear."""
    if not margin >= 0.0:
        raise ValueError("margin must be >= 0")
    reach = profile.hitbox.reach
    need = margin + SPACING / 2.0  # at the samples (see the module)
    rest = resting_height(profile.gear, profile.params.mass)
    start = course.start_state(rest)[0:3]
    for i, gate in enumerate(course.gates):
        gap = float(gate.signed_distance(gate.center)) - reach
        if gap < need:
            raise PlanError(
                f"gates[{i}]: a sphere of the drone's reach ({reach:.3f} m) does "
                f"not pass through its centre with a margin of {margin:g} m "
                f"(gap {gap:.3f} m)"
            )
    run = stop_run(course, reach, margin)
    if run < SPACING:
        raise PlanError(
            "no room past the last gate: the drone cannot go straight on "
            f"through it without coming within {margin:g} m of something"
        )
    last = course.gates[-1]
    end = last.center + run * _heading(last.yaw)

    n = len(course.gates)
    levels = [0] * n  # entry and exit step of each gate (0: none)
    pushes: list[list[tuple[float, np.ndarray]]] = [[] for _ in range(n + 1)]
    things = _distances(course)
    for _ in range(MAX_REPAIRS + 1):
        entries = [0.0 if k == 0 else ENTRY_STEPS[k - 1] * CLEAR_WAY for k in levels]
        waypoints, centres = [start], []
        for i, gate in enumerate(course.gates):
            heading = _heading(gate.yaw)
            waypoints += [p for _, p in sorted(pushes[i], key=lambda e: e[0])]
            if entries[i]:
                waypoints.append(gate.center - entries[i] * heading)
            centres.append(len(waypoints))
            waypoints.append(gate.center)
            if entries[i] and i < n - 1:  # the last: its stop run is its exit
                waypoints.append(gate.center + entries[i] * heading)
        waypoints += [p for _, p in sorted(pushes[n], key=lambda e: e[0])]
        waypoints.append(end)
        path = SmoothPath(np.array(waypoints), UP, _heading(last.yaw))
        gate_s = path.waypoint_s()[centres]
        worst = min(_gaps(course, path, reach, margin), key=lambda g: g.gap)
        if worst.gap >= need:
            return CoursePath(
                path, gate_s, tuple(entries), sum(map(len, pushes)), worst
            )
        # Crossing a gate too slanted: straighten it first.
        if worst.what.startswith("gates["):
            j = int(worst.what[6 : worst.what.index("]")])
            near = abs(worst.s - gate_s[j]) <= CLEAR_WAY + reach + margin
            if near and levels[j] < len(ENTRY_STEPS):
                levels[j] += 1
                continue
        # Otherwise move the path away where it is closest.
        if worst.s < SPACING:  # the drone taking off: nothing to move
            raise PlanError(
                f"start.position: taking off, the drone (reach {reach:.3f} m) "
                f"passes {worst.gap:.3f} m from {worst.what}, the margin is "
                f"{margin:g} m"
            )
        p = path.at(worst.s)
        away = _gradient(things[worst.what], p)
        moved = p + away * (need - worst.gap + SPACING)
        segment = int(np.searchsorted(gate_s, worst.s))
        pushes[segment].append((worst.s, moved))
    raise PlanError(
        f"the path cannot clear {worst.what}: after {MAX_REPAIRS} repairs the "
        f"drone (reach {reach:.3f} m) still passes {worst.gap:.3f} m from it, "
        f"the margin is {margin:g} m"
    )
