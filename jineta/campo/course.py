"""Courses: a room, its obstacles, the gates in order, the start and a time limit,
read from a YAML file.

A course file is strict: an unknown key, a missing key, a value of the wrong type
or size, a gate or obstacle outside the room, or a start inside an obstacle is an
error that says where it is (for example `gates[1].width`). A typo never passes
silently. Positions are NED like the rest of the simulator: z points down, so a
gate 1.5 m above the floor has z = -1.5. Angles are given in degrees (`yaw_deg`,
a heading: clockwise from North) and stored in radians.

The format (every key shown; `obstacles` and an obstacle's `yaw_deg` may be left
out):

    name: First course
    time_limit: 30                  # s
    room:
      size: [18.0, 10.0, 4.0]       # length North, width East, height [m]
    start:
      position: [1.5, 5.0]          # North, East, standing on the floor [m]
      yaw_deg: 0
    gates:                          # flown in this order
      - shape: rectangle
        center: [5.0, 5.0, -1.5]    # NED [m]
        yaw_deg: 0                  # the direction to fly through it
        width: 1.6
        height: 1.4
        thickness: 0.1
      - shape: circle
        center: [9.0, 3.0, -2.0]
        yaw_deg: 0
        radius: 0.8
        thickness: 0.1
    obstacles:
      - shape: box
        center: [12.0, 2.0, -1.0]
        size: [2.0, 1.0, 2.0]
        yaw_deg: 20
      - shape: cylinder
        base: [11.5, 6.6, 0.0]      # centre of its bottom face
        radius: 0.3
        height: 4.0
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import yaml

from jineta.campo.collision import CollisionMonitor
from jineta.campo.gates import CircularGate, Gate, RectangularGate
from jineta.campo.indoor import Box, Cylinder, Room
from jineta.campo.referee import Referee
from jineta.core import quaternion, strict
from jineta.core.strict import FileError

Obstacle = Box | Cylinder


class CourseError(FileError):
    """A course that cannot be flown as written; the message says where."""


@dataclass(frozen=True)
class Course:
    """A course: the room, its obstacles, the gates in order, the start (North,
    East on the floor [m], and a heading [rad]) and the time limit of a lap [s]."""

    name: str
    room: Room
    start: np.ndarray
    start_yaw: float
    gates: tuple[Gate, ...]
    obstacles: tuple[Obstacle, ...]
    time_limit: float

    def start_state(self, rest_height: float) -> np.ndarray:
        """The 13-element state standing on the floor at the start: centre of mass
        `rest_height` [m] above the floor (see jinete.contact.resting_height),
        level, facing the start heading, still."""
        y = np.zeros(13)
        y[0:2] = self.start
        y[2] = -rest_height
        y[6:10] = quaternion.from_euler(0.0, 0.0, self.start_yaw)
        return y

    def monitor(
        self,
        sphere_centers: npt.ArrayLike,
        sphere_radii: npt.ArrayLike,
        floor_points: npt.ArrayLike,
    ) -> CollisionMonitor:
        """A collision monitor for this course and a vehicle's hitbox and gear."""
        return CollisionMonitor(
            self.room,
            self.obstacles,
            sphere_centers,
            sphere_radii,
            floor_points,
            gates=self.gates,
        )

    def referee(
        self,
        sphere_centers: npt.ArrayLike,
        sphere_radii: npt.ArrayLike,
        floor_points: npt.ArrayLike,
    ) -> Referee:
        """A referee for a lap of this course (with its own collision monitor)."""
        monitor = self.monitor(sphere_centers, sphere_radii, floor_points)
        return Referee(self.gates, monitor, self.time_limit)


def load_course(path: str | Path) -> Course:
    """Read a course file (YAML); a CourseError says what is wrong and where."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise CourseError(f"{path}: not valid YAML: {error}") from None
    try:
        return course_from_dict(data)
    except CourseError as error:
        raise CourseError(f"{path}: {error}") from None


def course_to_dict(course: Course) -> dict[str, Any]:
    """The contents of a course file for this course: `course_from_dict` builds
    the same course back (yaws in degrees, as in a file; only floats, lists and
    text, so it can be written as YAML or JSON)."""

    def floats(vector: npt.ArrayLike) -> list[float]:
        return [float(v) for v in np.asarray(vector)]

    gates = []
    for gate in course.gates:
        if isinstance(gate, RectangularGate):
            shape = {
                "shape": "rectangle",
                "center": floats(gate.center),
                "yaw_deg": float(np.degrees(gate.yaw)),
                "width": float(gate.width),
                "height": float(gate.height),
            }
        else:
            shape = {
                "shape": "circle",
                "center": floats(gate.center),
                "yaw_deg": float(np.degrees(gate.yaw)),
                "radius": float(gate.radius),
            }
        gates.append({**shape, "thickness": float(gate.thickness)})
    obstacles = []
    for obstacle in course.obstacles:
        if isinstance(obstacle, Box):
            obstacles.append(
                {
                    "shape": "box",
                    "center": floats(obstacle.center),
                    "size": floats(obstacle.size),
                    "yaw_deg": float(np.degrees(obstacle.yaw)),
                }
            )
        else:
            obstacles.append(
                {
                    "shape": "cylinder",
                    "base": floats(obstacle.base),
                    "radius": float(obstacle.radius),
                    "height": float(obstacle.height),
                }
            )
    return {
        "name": course.name,
        "time_limit": float(course.time_limit),
        "room": {"size": floats(course.room.size)},
        "start": {
            "position": floats(course.start),
            "yaw_deg": float(np.degrees(course.start_yaw)),
        },
        "gates": gates,
        "obstacles": obstacles,
    }


def course_yaml(data: dict[str, Any], comments: str = "") -> str:
    """The text of a course file with these contents (as `course_to_dict` gives
    them), its positions and sizes on one line like the files written by hand,
    after `comments` (whole lines starting with "#")."""
    body = yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=1000
    )
    return (comments.rstrip() + "\n\n" if comments.strip() else "") + body


def course_from_dict(data: Any, ways: bool = True) -> Course:
    """Build a course from the contents of a course file (a dict). With
    `ways` (the default) every gate's frame and way through are checked too
    (`check_ways`); a generator that checks its drawings its own way may
    leave that to its last call."""
    try:
        course = _course(data)
        _refuse(_layout_problems(course))
        if ways:
            check_ways(course)
        return course
    except FileError as error:
        raise CourseError(str(error)) from None


def draft_course(data: Any) -> Course:
    """A course still being drawn (phase 21): its contents are read as strictly
    as a file's, but it may have no gates yet, and nothing checks where its parts
    are: `course_problems` says that."""
    try:
        return _course(data, least_gates=0)
    except FileError as error:
        raise CourseError(str(error)) from None


def course_problems(course: Course) -> list[str]:
    """Everything that keeps a course from being flown, in the words of the error
    `course_from_dict` raises: the first one is that error (phase 21: an editor
    shows them all at once). Two frames that touch are told once."""
    problems = [] if course.gates else ["gates: must be a list of at least one gate"]
    layout = list(_layout_problems(course))
    problems += layout
    # A gate that does not fit in the room has a wall in its way too: said once.
    outside = {text.split(":")[0] for text in layout}
    touching = set()
    for gate, other, text in _way_problems(course):
        if gate in outside and other == "":
            continue
        if "frame touches" in text:
            if (other, gate) in touching:
                continue
            touching.add((gate, other))
        problems.append(text)
    return problems


def _refuse(problems: Iterable[str]) -> None:
    """A CourseError with the first problem, if there is one."""
    for text in problems:
        raise CourseError(text)


def _course(data: Any, least_gates: int = 1) -> Course:
    fields = strict.keys(
        data, "course", ["name", "time_limit", "room", "start", "gates"], ["obstacles"]
    )
    name = fields["name"]
    if not isinstance(name, str) or not name.strip():
        raise CourseError("name: must be a non-empty text")
    time_limit = strict.positive(fields["time_limit"], "time_limit")

    room_fields = strict.keys(fields["room"], "room", ["size"])
    room = strict.build(
        lambda: Room(strict.vector(room_fields["size"], 3, "room.size")), "room"
    )

    start_fields = strict.keys(fields["start"], "start", ["position", "yaw_deg"])
    start = strict.vector(start_fields["position"], 2, "start.position")
    start_yaw = np.radians(strict.number(start_fields["yaw_deg"], "start.yaw_deg"))

    gates_data = fields["gates"]
    if not isinstance(gates_data, list) or len(gates_data) < least_gates:
        raise CourseError("gates: must be a list of at least one gate")
    gates = tuple(_gate(g, f"gates[{i}]") for i, g in enumerate(gates_data))

    obstacles_data = fields.get("obstacles", [])
    if obstacles_data is None:
        obstacles_data = []
    if not isinstance(obstacles_data, list):
        raise CourseError("obstacles: must be a list")
    obstacles = tuple(
        _obstacle(o, f"obstacles[{i}]") for i, o in enumerate(obstacles_data)
    )

    return Course(
        name.strip(), room, start, float(start_yaw), gates, obstacles, time_limit
    )


# ---- the parts of a file ------------------------------------------------------------


def _gate(data: Any, where: str) -> Gate:
    shape = strict.shape(data, where, ["rectangle", "circle"])
    if shape == "rectangle":
        f = strict.keys(
            data, where, ["shape", "center", "yaw_deg", "width", "height", "thickness"]
        )
        return strict.build(
            lambda: RectangularGate(
                strict.vector(f["center"], 3, f"{where}.center"),
                np.radians(strict.number(f["yaw_deg"], f"{where}.yaw_deg")),
                strict.positive(f["width"], f"{where}.width"),
                strict.positive(f["height"], f"{where}.height"),
                strict.positive(f["thickness"], f"{where}.thickness"),
            ),
            where,
        )
    f = strict.keys(data, where, ["shape", "center", "yaw_deg", "radius", "thickness"])
    return strict.build(
        lambda: CircularGate(
            strict.vector(f["center"], 3, f"{where}.center"),
            np.radians(strict.number(f["yaw_deg"], f"{where}.yaw_deg")),
            strict.positive(f["radius"], f"{where}.radius"),
            strict.positive(f["thickness"], f"{where}.thickness"),
        ),
        where,
    )


def _obstacle(data: Any, where: str) -> Obstacle:
    shape = strict.shape(data, where, ["box", "cylinder"])
    if shape == "box":
        f = strict.keys(data, where, ["shape", "center", "size"], ["yaw_deg"])
        yaw = strict.number(f.get("yaw_deg", 0.0), f"{where}.yaw_deg")
        return strict.build(
            lambda: Box(
                strict.vector(f["center"], 3, f"{where}.center"),
                strict.vector(f["size"], 3, f"{where}.size"),
                np.radians(yaw),
            ),
            where,
        )
    f = strict.keys(data, where, ["shape", "base", "radius", "height"])
    return strict.build(
        lambda: Cylinder(
            strict.vector(f["base"], 3, f"{where}.base"),
            strict.positive(f["radius"], f"{where}.radius"),
            strict.positive(f["height"], f"{where}.height"),
        ),
        where,
    )


def _layout_problems(course: Course) -> Iterator[str]:
    """Everything inside the room, and the start clear of every obstacle.

    A gate's whole frame must fit: its centre at least as far from every wall, the
    floor and the ceiling as the frame's farthest point from its centre (a simple,
    slightly cautious rule that does not depend on the gate's heading).
    """
    room = course.room
    hint = " (NED: z points down, so a point 1.5 m above the floor has z = -1.5)"
    for i, gate in enumerate(course.gates):
        if isinstance(gate, RectangularGate):
            reach = np.hypot(
                gate.width / 2 + gate.thickness, gate.height / 2 + gate.thickness
            )
        else:
            reach = gate.radius + gate.thickness
        if room.clearance(gate.center) < reach:
            yield f"gates[{i}]: the frame does not fit in the room{hint}"
    for i, obstacle in enumerate(course.obstacles):
        point = obstacle.center if isinstance(obstacle, Box) else obstacle.base
        if not room.contains(point):
            yield f"obstacles[{i}]: outside the room{hint}"
    foot = np.array([course.start[0], course.start[1], -0.01])
    if not room.contains(foot):
        yield "start.position: outside the room"
    for i, obstacle in enumerate(course.obstacles):
        if obstacle.signed_distance(foot) <= 0.0:
            yield f"start.position: inside obstacles[{i}]"


# ---- the gates' frames and ways through them -------------------------------------

# How far in front of and behind its opening a gate's way must be clear [m]
# (chosen: a drone comes in and goes out of a gate on a straight line).
CLEAR_WAY = 0.5

# Spacing of the points the checks below sample [m]. The signed distances of
# the room, the obstacles and the frames are exact (a point that far from a
# surface has nothing of it closer), so a sample farther from an obstacle than
# the gap to the points it stands for proves them clear: the checks err on the
# safe side by at most this spacing, never let an overlap through.
SPACING = 0.05


def _frame_samples(gate: Gate) -> tuple[np.ndarray, float]:
    """Points along the centre line of a gate's frame (NED) and the radius
    around them that holds the whole frame (half the spacing along the line
    and the bar's cross-section: a square bar's half diagonal, a tube's
    radius)."""
    t = gate.thickness
    if isinstance(gate, RectangularGate):
        a, b = gate.width / 2.0 + t / 2.0, gate.height / 2.0 + t / 2.0
        count = int(np.ceil(8.0 * max(a, b) / (SPACING / 2.0)))
        s = np.linspace(0.0, 1.0, count, endpoint=False)
        # Round the rectangle's perimeter, one side after the other.
        perimeter = 4.0 * (a + b)
        d = s * perimeter
        u = np.select(
            [d < 2 * a, d < 2 * a + 2 * b, d < 4 * a + 2 * b],
            [-a + d, a + 0 * d, a - (d - 2 * a - 2 * b)],
            -a + 0 * d,
        )
        v = np.select(
            [d < 2 * a, d < 2 * a + 2 * b, d < 4 * a + 2 * b],
            [-b + 0 * d, -b + (d - 2 * a), b + 0 * d],
            b - (d - 4 * a - 2 * b),
        )
        step = perimeter / count
        cross = t / np.sqrt(2.0)
    else:
        r = gate.radius + t / 2.0
        count = int(np.ceil(2.0 * np.pi * r / (SPACING / 2.0)))
        angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        u, v = r * np.cos(angle), r * np.sin(angle)
        step = 2.0 * np.pi * r / count
        cross = t / 2.0
    return _from_gate(gate, np.zeros_like(u), u, v), float(np.hypot(step / 2, cross))


def _way_samples(gate: Gate) -> np.ndarray:
    """Points every `SPACING` (at most) of a gate's way: its opening, from
    `CLEAR_WAY` in front of it to `CLEAR_WAY` behind."""
    if isinstance(gate, RectangularGate):
        half = np.array([gate.width, gate.height]) / 2.0
    else:
        half = np.array([gate.radius, gate.radius])
    axes = [
        np.linspace(-h, h, int(np.ceil(2.0 * h / SPACING)) + 1)
        for h in (CLEAR_WAY, *half)
    ]
    n, u, v = (a.ravel() for a in np.meshgrid(*axes, indexing="ij"))
    if isinstance(gate, CircularGate):
        keep = u * u + v * v <= gate.radius**2
        n, u, v = n[keep], u[keep], v[keep]
    return _from_gate(gate, n, u, v)


def _from_gate(gate: Gate, n: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Points given in a gate's axes (n along its heading, u to its right, v
    down) in NED."""
    c, s = np.cos(gate.yaw), np.sin(gate.yaw)
    north = n * c - u * s
    east = n * s + u * c
    return gate.center + np.stack([north, east, v], axis=-1)


def check_ways(course: Course) -> None:
    """Every gate's frame clear of the obstacles and of the other frames, and
    its way (`CLEAR_WAY` in front of and behind its opening) clear of the
    obstacles, the other frames, the walls, the floor and the ceiling. A
    CourseError says which gate and what is in the way (see `SPACING`)."""
    _refuse(text for _, _, text in _way_problems(course))


def _way_problems(course: Course) -> Iterator[tuple[str, str, str]]:
    """What `check_ways` refuses: the gate, the other part ("" for the room) and
    the words."""
    for i, gate in enumerate(course.gates):
        here = f"gates[{i}]"
        frame, reach = _frame_samples(gate)
        for j, obstacle in enumerate(course.obstacles):
            if np.min(obstacle.signed_distance(frame)) <= reach:
                other = f"obstacles[{j}]"
                yield here, other, f"{here}: its frame touches {other}"
        for j, second in enumerate(course.gates):
            if j != i and np.min(second.signed_distance(frame)) <= reach:
                other = f"gates[{j}]"
                yield here, other, f"{here}: its frame touches {other}'s"
        way = _way_samples(gate)
        where = f"{here}: {{}} is in its way (within {CLEAR_WAY:g} m of its opening)"
        if np.min(course.room.clearance(way)) <= SPACING:
            yield here, "", where.format("a wall, the floor or the ceiling")
        for j, obstacle in enumerate(course.obstacles):
            if np.min(obstacle.signed_distance(way)) <= SPACING:
                other = f"obstacles[{j}]"
                yield here, other, where.format(other)
        for j, second in enumerate(course.gates):
            if j != i and np.min(second.signed_distance(way)) <= SPACING:
                other = f"gates[{j}]"
                yield here, other, where.format(f"{other}'s frame")


# ---- a drone on the course -------------------------------------------------------


@dataclass(frozen=True)
class Fit:
    """How a drone fits a place of a course: `clearance` [m], the smallest gap
    between its hitbox and anything there (< 0: it reaches that far in), and
    what is closest (`what`)."""

    where: str
    clearance: float
    what: str


def drone_fit(
    course: Course,
    sphere_centers: npt.ArrayLike,
    sphere_radii: npt.ArrayLike,
    rest_height: float,
) -> list[Fit]:
    """How a drone (its hitbox's spheres in body axes, and how high its centre
    of mass stands on the floor) fits the course: standing on its start (the
    walls, the ceiling, the obstacles and the frames; the floor is its landing
    gear's), and through every gate, level and centred, heading through it
    (its hitbox's outline against the frame: each sphere where it crosses the
    gate's plane). A drone that does not fit through a gate that way would
    have to cross it tilted or off-centre."""
    centers = np.asarray(sphere_centers, dtype=float)
    radii = np.asarray(sphere_radii, dtype=float)
    state = course.start_state(rest_height)
    rotation = quaternion.to_matrix(state[6:10])
    spheres = state[0:3] + centers @ rotation.T
    gaps = {"a wall or the ceiling": course.room.wall_clearance(spheres) - radii}
    for j, obstacle in enumerate(course.obstacles):
        gaps[f"obstacles[{j}]"] = obstacle.signed_distance(spheres) - radii
    for j, gate in enumerate(course.gates):
        gaps[f"gates[{j}]'s frame"] = gate.signed_distance(spheres) - radii
    what = min(gaps, key=lambda k: np.min(gaps[k]))
    fits = [Fit("start", float(np.min(gaps[what])), what)]
    for i, gate in enumerate(course.gates):
        outline = _from_gate(gate, np.zeros(len(centers)), centers[:, 1], centers[:, 2])
        gap = float(np.min(gate.signed_distance(outline) - radii))
        fits.append(Fit(f"gates[{i}]", gap, "its frame"))
    return fits


def check_fit(
    course: Course,
    sphere_centers: npt.ArrayLike,
    sphere_radii: npt.ArrayLike,
    rest_height: float,
) -> None:
    """A CourseError when a drone does not fit the course (`drone_fit`)."""
    for fit in drone_fit(course, sphere_centers, sphere_radii, rest_height):
        if fit.clearance <= 0.0:
            if fit.where == "start":
                raise CourseError(
                    f"start.position: the drone standing there reaches "
                    f"{-fit.clearance:.3f} m into {fit.what}"
                )
            raise CourseError(
                f"{fit.where}: the drone does not fit through it level and "
                f"centred (its hitbox reaches {-fit.clearance:.3f} m into the frame)"
            )
