"""What a course file and a drone file make, checked as a training reads them."""

from pathlib import Path
from typing import Any

import yaml

from jineta.campo.course import CLEAR_WAY, Course, course_from_dict, drone_fit
from jineta.core.environment import GRAVITY
from jineta.core.strict import FileError
from jineta.jinete.contact import resting_height
from jineta.jinete.px4 import PX4RateParams, hover_thrust
from jineta.picadero.drone import IRIS_DRONE, Drone, drone_from_dict, px4_file
from jineta.picadero.px4_parameters import notes, read_parameters
from jineta.picadero.randomization import NARROWED, NONE, Randomization
from jineta.picadero.training import TRAINING_MARGIN


def kind_of(data: Any) -> str:
    """ "course" or "drone", from a file's keys; FileError when neither."""
    if isinstance(data, dict) and "gates" in data:
        return "course"
    if isinstance(data, dict) and "vehicle" in data:
        return "drone"
    raise FileError(
        "neither a course file (it has 'gates') nor a drone file ('vehicle')"
    )


def read(path: Path) -> tuple[str, Any, Any]:
    """The kind of a file, what it builds, and its contents. FileError when
    it cannot be read or used (its message names the file)."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise FileError(f"{path}: {error.strerror}") from None
    except yaml.YAMLError as error:
        raise FileError(f"{path}: not valid YAML: {error}") from None
    try:
        kind = kind_of(data)
        if kind == "course":
            return kind, course_from_dict(data), data
        return kind, drone_from_dict(data, path.parent), data
    except FileError as error:
        raise FileError(f"{path}: {error}") from None


def thrust_to_weight(drone: Drone) -> float:
    params = drone.profile.params
    return len(params.rotors) * params.max_rotor_thrust / (params.mass * GRAVITY)


def drawn_thrust_to_weight(drone: Drone) -> tuple[float, float]:
    """The least and the most thrust-to-weight ratio its ranges can draw."""
    r = drone.ranges
    nominal = thrust_to_weight(drone)
    low = r.thrust_coefficient[0] * r.max_rotor_speed[0] ** 2 / r.mass[1]
    high = r.thrust_coefficient[1] * r.max_rotor_speed[1] ** 2 / r.mass[0]
    return nominal * low, nominal * high


def _ranges_name(ranges: Randomization) -> str:
    for name, preset in (
        ("narrowed", NARROWED),
        ("phase 12", Randomization()),
        ("none", NONE),
    ):
        if ranges == preset:
            return name
    return "its own"


def describe_drone(drone: Drone, data: Any, folder: Path) -> list[str]:
    """What a drone file makes, a line each."""
    params, gains, gear, hitbox = drone.profile
    rest = resting_height(gear, params.mass)
    side = hitbox.extent([0, 1, 0]) + hitbox.extent([0, -1, 0])
    length = hitbox.extent([1, 0, 0]) + hitbox.extent([-1, 0, 0])
    top = hitbox.extent([0, 0, -1])
    lines = [
        f"mass {params.mass:.3f} kg, {len(params.rotors)} rotors, "
        f"thrust-to-weight {thrust_to_weight(drone):.2f}, "
        f"hover thrust {hover_thrust(params):.3f} of full",
        f"hitbox: {len(hitbox.radii)} spheres, {length:.2f} m long, "
        f"{side:.2f} m across; it stands with its centre of mass {rest:.3f} m "
        f"up and reaches {rest + top:.2f} m",
    ]
    default = PX4RateParams().to_px4()
    changed = {k: v for k, v in drone.px4.to_px4().items() if v != default[k]}
    loop = (
        "PX4's defaults"
        if not changed
        else "PX4's defaults but " + ", ".join(f"{k} {v:g}" for k, v in changed.items())
    )
    lines.append(f"PX4 rate loop: {loop}")
    low, high = drawn_thrust_to_weight(drone)
    latency = drone.ranges.latency
    lines.append(
        f"ranges: {_ranges_name(drone.ranges)}; thrust-to-weight drawn from "
        f"{low:.2f} to {high:.2f}, latency {1000 * latency[0]:.0f}-"
        f"{1000 * latency[1]:.0f} ms"
    )
    if gains is IRIS_DRONE.profile.gains:
        lines.append("Jineta's loops: the Iris's gains")
    params_path = px4_file(data, folder)
    if params_path is not None:
        lines.extend(
            f"note: {text}" for text in notes(read_parameters(params_path), params)
        )
    return lines


def describe_course(course: Course) -> list[str]:
    """What a course file makes, a line each."""
    length, width, height = course.room.size
    return [
        f"room {length:g} x {width:g} x {height:g} m, {len(course.gates)} gates, "
        f"{len(course.obstacles)} obstacles, time limit {course.time_limit:g} s",
        f"every frame clear, every gate's way clear for {CLEAR_WAY:g} m in and out",
    ]


def describe_fit(course: Course, drone: Drone) -> tuple[list[str], bool]:
    """How a drone fits a course: lines, and whether it fits."""
    params, _, gear, hitbox = drone.profile
    fits = drone_fit(
        course, hitbox.centers, hitbox.radii, resting_height(gear, params.mass)
    )
    gaps = ", ".join(f"{fit.where} {fit.clearance:.2f} m" for fit in fits)
    lines = [f"the {drone.name} on it (the smallest gap at each place): {gaps}"]
    ok = True
    for fit in fits:
        if fit.clearance <= 0.0:
            ok = False
            lines.append(
                f"error: {fit.where}: the {drone.name} reaches "
                f"{-fit.clearance:.3f} m into {fit.what}"
                + ("" if fit.where == "start" else " (level and centred)")
            )
        elif fit.clearance < TRAINING_MARGIN:
            lines.append(
                f"warning: {fit.where}: {fit.clearance:.3f} m, less than the "
                f"training's margin ({TRAINING_MARGIN:g} m), with which a "
                "training refuses this course"
            )
    return lines, ok


def check(paths: list[Path]) -> tuple[list[str], bool]:
    """Every file read, described; the courses with the drone (the Iris when
    no drone file is given, at most one). Lines to print, and whether all is
    well."""
    lines: list[str] = []
    ok = True
    courses: list[tuple[Path, Course]] = []
    drones: list[tuple[Path, Drone]] = []
    for path in paths:
        try:
            kind, built, data = read(path)
        except FileError as error:
            lines.append(f"error: {error}")
            ok = False
            continue
        if kind == "course":
            lines.append(f"{path}: course '{built.name}', read")
            lines.extend(f"  {line}" for line in describe_course(built))
            courses.append((path, built))
        else:
            lines.append(f"{path}: drone '{built.name}', read")
            lines.extend(
                f"  {line}" for line in describe_drone(built, data, path.parent)
            )
            drones.append((path, built))
    if len(drones) > 1:
        lines.append("error: one drone at a time to check courses with")
        return lines, False
    drone = drones[0][1] if drones else IRIS_DRONE
    for path, course in courses:
        fit_lines, fits = describe_fit(course, drone)
        lines.append(f"{path}:")
        lines.extend(f"  {line}" for line in fit_lines)
        ok = ok and fits
    return lines, ok


def template(kind: str, root: Path, name: str) -> str:
    """A file to start from: the repository's own example with its name
    changed (the first course, the Iris)."""
    source = {
        "course": root / "courses" / "first_course.yaml",
        "drone": root / "drones" / "iris.yaml",
    }[kind]
    text = source.read_text(encoding="utf-8")
    old = {"course": "name: First course", "drone": "name: Iris"}[kind]
    if old not in text:
        raise ValueError(f"{source}: no '{old}' line to rename")
    header = (
        f"# Made by `python -m taller new {kind}` from {source.name}: change it,\n"
        f"# then `python -m taller check <this file>`.\n"
    )
    return header + text.replace(old, f"name: {name}", 1)
