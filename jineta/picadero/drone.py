"""Drones written as files: a profile, its PX4 and its ranges, from anyone.

A drone file (`drones/*.yaml`) holds everything Jineta needs to fly and train a
multirotor it has never seen: its physical numbers, how it stands on the floor
and what of it can touch a wall, the gains of Jineta's own loops, the
parameters of PX4's rate loop it flies with, and the ranges its numbers are
drawn from in training (how well they are known). It is read as strictly as a
course file (`campo.course`): an unknown key, a missing one, a number out of
place is an error that says where (`vehicle.rotors[2].spin`). Every section
names where its numbers come from in a required `source` (a text: a file, a
document, a measurement), because the comments of a YAML file are lost once it
is read, and a drone travels inside the agents trained on it.

The format (`drones/iris.yaml` is the commented example; optional sections and
keys are marked):

    name: Iris
    frame: flu                  # axes of every position in the file: frd
                                #   (x forward, y right, z down) or flu
                                #   (x forward, y left, z up: Gazebo, ROS)
    center_of_mass: [0, 0, 0]   # (optional) where the centre of mass is from
                                #   the point every position is measured from
                                #   (a box without a center is centred there)
    vehicle:
      source: where the numbers come from
      mass: 1.52                                    # kg
      inertia: [0.029125, 0.029125, 0.055225]       # diagonal, or 3 rows of 3
      rotors:                   # in PX4's motor order
        - {position: [0.13, -0.22, 0.023], spin: ccw}   # ccw or cw, from above
        - ...
      thrust_coefficient: 5.84e-6     # T = k w^2 [N/(rad/s)^2]
      moment_constant: 0.06           # torque / thrust [m]
      max_rotor_speed: 1100.0         # rad/s
      rotor_drag_coefficient: 0.000175
      body_drag_area: [0.0152, 0.0152, 0.0152]      # CdA in body axes [m^2]
      motor_time_constant_up: 0.0125      # s (optional, 0: no lag)
      motor_time_constant_down: 0.025     # s (optional)
      propeller_radius: 0.128             # m (optional, 0: not known)
      reference_density: 1.225            # kg/m^3 (optional)
    landing_gear:
      source: ...
      box: [0.47, 0.47, 0.11]   # its bottom corners, or points: [[x, y, z], ...]
      sink: 0.001               # m at rest, and damping_ratio; or stiffness
      damping_ratio: 0.5        #   [N/m] and damping [N s/m] of each point
      friction: 1.0
      slip_speed: 0.2           # m/s
    hitbox:                     # spheres that hold everything that can touch
      source: ...
      rotors: {thickness: 0.005}  # one sphere per propeller disc (optional)
      boxes:                      # boxes cut into cells, one sphere each
        - {size: [0.47, 0.47, 0.11], divisions: [3, 3, 1]}  # center: optional
      spheres:                    # (optional) [{center: [x, y, z], radius: r}]
    gains:                      # optional: Jineta's loops (rate, attitude,
      source: ...               #   velocity); left out, the Iris's, whose
      rate: {kp: [...], ki: [...], integral_limit: [...]}   # units do not
      attitude: {kp: [...], rate_limit: [...]}              # depend on the
      velocity: {kp: [...], ki: [...], integral_limit: [...],  # vehicle
                 max_tilt_deg: 45, thrust_range: [0.1, 0.9]}
      position: {kp: [0.95, 0.95, 1.0]}   # optional (phase 16): left out,
                                          #   PX4's MPC_XY_P and MPC_Z_P
    px4:                        # optional: PX4's rate loop by PX4's names
      source: ...               #   (MC_ROLLRATE_P ...); a name left out keeps
      file: my_drone.params     #   the file's (optional: the drone's own PX4
      MC_ROLLRATE_K: 1.0        #   parameters, a QGroundControl .params file
                                #   next to this one, picadero.px4_parameters)
                                #   or PX4's default; the whole section left
                                #   out: PX4's defaults
    ranges:                     # optional: the randomisation in training
      source: ...
      preset: narrowed          # narrowed, phase12 or none (optional)
      mass: [0.95, 1.05]        # factors on the profile's numbers; latency
                                #   in seconds (see picadero.randomization)
    build:                      # optional: the parts the hangar made it from
      frame: ...                #   (phase 22, guarnes.build), to open it there
                                #   and to draw it: what flies is the numbers above

Left out, the gains are the Iris's (they are expressed per unit of angular
acceleration and of acceleration, not of torque or force, so they carry over),
the PX4 parameters are PX4's defaults and the ranges are the narrowed ones of
phase 14b (the rules of `riendas/FIRST_FLIGHTS.md`, for any drone flown by
them). `THR_MDL_FAC` is always 1: Jineta's rotor turns at its signal times its
maximum speed, which is PX4's motor model inverted exactly; a real drone's
factor describes its motors, which the profile's thrust coefficient stands for.

`drone_to_dict` writes a drone back in the explicit form (positions in frd, the
gear's points, stiffness and damping, every sphere, every gain and range), so
`drone_from_dict(drone_to_dict(d))` is the same drone: that is what an agent
keeps.
"""

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from jineta.core import strict
from jineta.core.inertia import inertia_tensor
from jineta.core.strict import FileError
from jineta.guarnes.build import Recipe, recipe_from_dict
from jineta.jinete.contact import LandingGear, box_bottom_corners
from jineta.jinete.control import (
    PX4_POSITION_GAINS,
    AttitudeGains,
    MultirotorGains,
    PositionGains,
    RateGains,
    VelocityGains,
)
from jineta.jinete.hitbox import Hitbox, box_spheres, rotor_spheres, union
from jineta.jinete.multirotor import MultirotorParams, Rotor
from jineta.jinete.profiles import IRIS_GAINS, MULTIROTOR_PROFILES, MultirotorProfile
from jineta.jinete.px4 import PX4RateParams, px4_parameter_names
from jineta.picadero.px4_parameters import check_geometry, rate_loop, read_parameters
from jineta.picadero.randomization import NARROWED, NONE, Randomization


class DroneError(FileError):
    """A drone file that cannot be flown as written; the message says where."""


SECTIONS = ("vehicle", "landing_gear", "hitbox", "gains", "px4", "ranges")

# Where the numbers of a section left out come from.
DEFAULT_SOURCES = {
    "gains": "the Iris's gains (jineta/jinete/profiles.py), whose units do not "
    "depend on the vehicle",
    "px4": "PX4's defaults (PX4-Autopilot main at b5f21ea)",
    "ranges": "the narrowed ranges of phase 14b (picadero.randomization."
    "NARROWED), held by the rules of riendas/FIRST_FLIGHTS.md",
}

# Named sets of ranges a file can start from.
PRESETS = {"narrowed": NARROWED, "phase12": Randomization(), "none": NONE}

# PX4's motor model: Jineta's rotors are factor 1 (see the module).
THRUST_MODEL = "THR_MDL_FAC"


@dataclass(frozen=True, eq=False)
class Drone:
    """A drone as Jineta flies and trains it: its profile (physical numbers,
    gains, landing gear, hitbox), PX4's rate-loop parameters it flies with,
    the ranges its numbers are drawn from in training, and where each part
    comes from (`sources`, by section). `build`: the parts the hangar made it
    from, if it did (phase 22): to open it again and to draw it, never to fly."""

    name: str
    profile: MultirotorProfile
    px4: PX4RateParams = field(default_factory=PX4RateParams)
    ranges: Randomization = NARROWED
    sources: dict[str, str] = field(default_factory=dict)
    build: Recipe | None = None

    def same_as(self, other: "Drone") -> bool:
        """The same drone (every number, every source)."""
        return drone_to_dict(self) == drone_to_dict(other)


# The Iris of `jinete.profiles` as a drone (`drones/iris.yaml` is the same).
IRIS_DRONE = Drone(
    "Iris",
    MULTIROTOR_PROFILES["iris"],
    PX4RateParams(),
    NARROWED,
    {
        "vehicle": "jineta/jinete/profiles.py: IRIS",
        "landing_gear": "jineta/jinete/profiles.py: IRIS_LANDING_GEAR",
        "hitbox": "jineta/jinete/profiles.py: IRIS_HITBOX",
        "gains": "jineta/jinete/profiles.py: IRIS_GAINS",
        "px4": DEFAULT_SOURCES["px4"],
        "ranges": DEFAULT_SOURCES["ranges"],
    },
)


def load_drone(path: str | Path) -> Drone:
    """Read a drone file (YAML); a DroneError says what is wrong and where."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise DroneError(f"{path}: not valid YAML: {error}") from None
    try:
        return drone_from_dict(data, path.parent)
    except DroneError as error:
        raise DroneError(f"{path}: {error}") from None


def drone_from_dict(data: Any, folder: str | Path | None = None) -> Drone:
    """Build a drone from the contents of a drone file (a dict); a PX4
    parameter file it names (`px4.file`) is read from `folder` (the drone
    file's)."""
    try:
        return _drone(data, None if folder is None else Path(folder))
    except FileError as error:
        raise DroneError(str(error)) from None


def px4_file(data: Any, folder: str | Path) -> Path | None:
    """The PX4 parameter file a drone file's contents name, if any."""
    if isinstance(data, dict) and isinstance(data.get("px4"), dict):
        name = data["px4"].get("file")
        if isinstance(name, str):
            return Path(folder) / name
    return None


# ---- reading ------------------------------------------------------------------------


def _drone(data: Any, folder: Path | None) -> Drone:
    f = strict.keys(
        data,
        "drone",
        ["name", "frame", "vehicle", "landing_gear", "hitbox"],
        ["center_of_mass", "gains", "px4", "ranges", "build"],
    )
    # The hangar's: read as strictly, and flown without it.
    build = recipe_from_dict(f["build"]) if "build" in f else None
    name = strict.text(f["name"], "name")
    frame = f["frame"]
    if frame not in ("frd", "flu"):
        raise DroneError(f"frame: '{frame}' is not one of frd, flu")

    def frd(p: np.ndarray) -> np.ndarray:
        return p if frame == "frd" else np.array([p[0], -p[1], -p[2]])

    com = frd(
        strict.vector(f.get("center_of_mass", [0.0, 0.0, 0.0]), 3, "center_of_mass")
    )

    def position(value: Any, where: str) -> np.ndarray:
        """A position of the file: from its origin, in its frame; from the
        centre of mass in frd."""
        return frd(strict.vector(value, 3, where)) - com

    sources: dict[str, str] = {}

    def section(key: str, required: list[str], optional: list[str]) -> dict | None:
        if key not in f:
            sources[key] = DEFAULT_SOURCES[key]
            return None
        s = strict.keys(f[key], key, ["source", *required], optional)
        sources[key] = strict.text(s["source"], f"{key}.source")
        return s

    params = _vehicle(section("vehicle", *VEHICLE_KEYS), position)
    gear = _gear(section("landing_gear", [], GEAR_KEYS), params.mass, position, com)
    hitbox = _hitbox(
        section("hitbox", [], ["rotors", "boxes", "spheres"]), params, position
    )
    gains_data = section("gains", ["rate", "attitude", "velocity"], ["position"])
    gains = IRIS_GAINS if gains_data is None else _gains(gains_data)
    px4_data = section("px4", [], ["file", *px4_parameter_names()])
    px4 = PX4RateParams() if px4_data is None else _px4(px4_data, folder, params)
    ranges_data = section("ranges", [], ["preset", *RANGE_NAMES])
    ranges = NARROWED if ranges_data is None else _ranges(ranges_data)
    return Drone(
        name,
        MultirotorProfile(params, gains, gear, hitbox),
        px4,
        ranges,
        {key: sources[key] for key in SECTIONS},
        build,
    )


VEHICLE_KEYS = (
    [
        "mass",
        "inertia",
        "rotors",
        "thrust_coefficient",
        "moment_constant",
        "max_rotor_speed",
        "rotor_drag_coefficient",
        "body_drag_area",
    ],
    [
        "motor_time_constant_up",
        "motor_time_constant_down",
        "propeller_radius",
        "reference_density",
    ],
)

SPINS = {"ccw": 1, "cw": -1}


def _vehicle(v: Any, position) -> MultirotorParams:
    w = "vehicle"
    inertia_data = v["inertia"]
    if isinstance(inertia_data, list) and len(inertia_data) == 3:
        if all(isinstance(row, list) for row in inertia_data):
            inertia = np.array(
                [
                    strict.vector(row, 3, f"{w}.inertia[{i}]")
                    for i, row in enumerate(inertia_data)
                ]
            )
        else:
            inertia = np.diag(strict.vector(inertia_data, 3, f"{w}.inertia"))
    else:
        raise DroneError(
            f"{w}.inertia: must be its diagonal (3 numbers) or 3 rows of 3 [kg m^2]"
        )
    inertia = strict.build(lambda: inertia_tensor(inertia), f"{w}.inertia")
    rotors = []
    for i, r in enumerate(strict.items(v["rotors"], f"{w}.rotors", least=1)):
        where = f"{w}.rotors[{i}]"
        rf = strict.keys(r, where, ["position", "spin"])
        if rf["spin"] not in SPINS:
            raise DroneError(f"{where}.spin: '{rf['spin']}' is not one of ccw, cw")
        rotors.append(
            Rotor(position(rf["position"], f"{where}.position"), SPINS[rf["spin"]])
        )

    def optional(key: str, default: float) -> float:
        if key not in v:
            return default
        return strict.non_negative(v[key], f"{w}.{key}")

    return strict.build(
        lambda: MultirotorParams(
            mass=strict.positive(v["mass"], f"{w}.mass"),
            inertia=inertia,
            rotors=tuple(rotors),
            thrust_coefficient=strict.positive(
                v["thrust_coefficient"], f"{w}.thrust_coefficient"
            ),
            moment_constant=strict.non_negative(
                v["moment_constant"], f"{w}.moment_constant"
            ),
            max_rotor_speed=strict.positive(
                v["max_rotor_speed"], f"{w}.max_rotor_speed"
            ),
            rotor_drag_coefficient=strict.non_negative(
                v["rotor_drag_coefficient"], f"{w}.rotor_drag_coefficient"
            ),
            body_drag_area=strict.vector(v["body_drag_area"], 3, f"{w}.body_drag_area"),
            reference_density=strict.positive(
                v.get("reference_density", 1.225), f"{w}.reference_density"
            ),
            motor_time_constant_up=optional("motor_time_constant_up", 0.0),
            motor_time_constant_down=optional("motor_time_constant_down", 0.0),
            propeller_radius=optional("propeller_radius", 0.0),
        ),
        w,
    )


GEAR_KEYS = [
    "box",
    "points",
    "sink",
    "damping_ratio",
    "stiffness",
    "damping",
    "friction",
    "slip_speed",
]


def _gear(g: Any, mass: float, position, com: np.ndarray) -> LandingGear:
    w = "landing_gear"
    if ("box" in g) == ("points" in g):
        raise DroneError(f"{w}: give either 'box' (its bottom corners) or 'points'")
    if "box" in g:
        size = strict.vector(g["box"], 3, f"{w}.box")
        if not np.all(size > 0.0):
            raise DroneError(f"{w}.box: every side must be > 0")
        points = box_bottom_corners(size) - com  # a box centred on the origin
    else:
        rows = strict.items(g["points"], f"{w}.points", least=1)
        points = np.array([position(p, f"{w}.points[{i}]") for i, p in enumerate(rows)])
    sized = "sink" in g or "damping_ratio" in g
    given = "stiffness" in g or "damping" in g
    if sized == given:
        raise DroneError(
            f"{w}: give either 'sink' and 'damping_ratio' or 'stiffness' and 'damping'"
        )
    for key in ("friction", "slip_speed"):
        if key not in g:
            raise DroneError(f"{w}: missing key '{key}'")
    friction = strict.non_negative(g["friction"], f"{w}.friction")
    slip = strict.positive(g["slip_speed"], f"{w}.slip_speed")
    if sized:
        for key in ("sink", "damping_ratio"):
            if key not in g:
                raise DroneError(f"{w}: missing key '{key}'")
        return strict.build(
            lambda: LandingGear.from_damping_ratio(
                points,
                mass,
                strict.positive(g["sink"], f"{w}.sink"),
                strict.non_negative(g["damping_ratio"], f"{w}.damping_ratio"),
                friction,
                slip,
            ),
            w,
        )
    for key in ("stiffness", "damping"):
        if key not in g:
            raise DroneError(f"{w}: missing key '{key}'")
    return strict.build(
        lambda: LandingGear(
            points,
            strict.positive(g["stiffness"], f"{w}.stiffness"),
            strict.non_negative(g["damping"], f"{w}.damping"),
            friction,
            slip,
        ),
        w,
    )


def _hitbox(h: Any, params: MultirotorParams, position) -> Hitbox:
    w = "hitbox"
    parts = []
    if "rotors" in h:
        rf = strict.keys(h["rotors"], f"{w}.rotors", ["thickness"])
        if not params.propeller_radius > 0.0:
            raise DroneError(
                f"{w}.rotors: the vehicle needs its propeller_radius for these spheres"
            )
        thickness = strict.non_negative(rf["thickness"], f"{w}.rotors.thickness")
        hubs = [rotor.position for rotor in params.rotors]
        parts.append(rotor_spheres(hubs, params.propeller_radius, thickness))
    for i, b in enumerate(strict.items(h.get("boxes"), f"{w}.boxes")):
        where = f"{w}.boxes[{i}]"
        bf = strict.keys(b, where, ["size", "divisions"], ["center"])
        size = strict.vector(bf["size"], 3, f"{where}.size")
        divisions = strict.items(bf["divisions"], f"{where}.divisions")
        if len(divisions) != 3:
            raise DroneError(f"{where}.divisions: must be a list of 3 whole numbers")
        cells = [
            strict.integer(d, f"{where}.divisions[{j}]", least=1)
            for j, d in enumerate(divisions)
        ]
        box = strict.build(lambda s=size, c=cells: box_spheres(s, c), where)
        center = position(bf.get("center", [0.0, 0.0, 0.0]), f"{where}.center")
        parts.append(Hitbox(box.centers + center, box.radii))
    for i, s in enumerate(strict.items(h.get("spheres"), f"{w}.spheres")):
        where = f"{w}.spheres[{i}]"
        sf = strict.keys(s, where, ["center", "radius"])
        parts.append(
            Hitbox(
                [position(sf["center"], f"{where}.center")],
                [strict.positive(sf["radius"], f"{where}.radius")],
            )
        )
    if not parts:
        raise DroneError(f"{w}: give at least one of rotors, boxes, spheres")
    return union(*parts)


def _gains(g: Any) -> MultirotorGains:
    w = "gains"
    rate = strict.keys(g["rate"], f"{w}.rate", ["kp", "ki", "integral_limit"])
    att = strict.keys(g["attitude"], f"{w}.attitude", ["kp", "rate_limit"])
    vel = strict.keys(
        g["velocity"],
        f"{w}.velocity",
        ["kp", "ki", "integral_limit", "max_tilt_deg"],
        ["thrust_range"],
    )
    position = PX4_POSITION_GAINS
    if "position" in g:
        pos = strict.keys(g["position"], f"{w}.position", ["kp"])
        position = strict.build(
            lambda: PositionGains(strict.vector(pos["kp"], 3, f"{w}.position.kp")),
            f"{w}.position",
        )

    def axes(data: dict, key: str, where: str) -> np.ndarray:
        return strict.vector(data[key], 3, f"{where}.{key}")

    thrust_range = (0.1, 0.9)
    if "thrust_range" in vel:
        low, high = strict.vector(vel["thrust_range"], 2, f"{w}.velocity.thrust_range")
        thrust_range = (float(low), float(high))
    return MultirotorGains(
        rate=strict.build(
            lambda: RateGains(
                *(axes(rate, k, f"{w}.rate") for k in ("kp", "ki", "integral_limit"))
            ),
            f"{w}.rate",
        ),
        attitude=strict.build(
            lambda: AttitudeGains(
                *(axes(att, k, f"{w}.attitude") for k in ("kp", "rate_limit"))
            ),
            f"{w}.attitude",
        ),
        velocity=strict.build(
            lambda: VelocityGains(
                *(
                    axes(vel, k, f"{w}.velocity")
                    for k in ("kp", "ki", "integral_limit")
                ),
                max_tilt=np.radians(
                    strict.number(vel["max_tilt_deg"], f"{w}.velocity.max_tilt_deg")
                ),
                thrust_range=thrust_range,
            ),
            f"{w}.velocity",
        ),
        position=position,
    )


def _px4(p: Any, folder: Path | None, params: MultirotorParams) -> PX4RateParams:
    values = {
        name: strict.number(value, f"px4.{name}")
        for name, value in p.items()
        if name not in ("source", "file")
    }
    if values.get(THRUST_MODEL, 1.0) != 1.0:
        raise DroneError(
            f"px4.{THRUST_MODEL}: Jineta's rotors are PX4's motor model inverted "
            "exactly (1); a real drone's factor describes its motors, which the "
            "vehicle's thrust coefficient stands for: leave it out"
        )
    base = PX4RateParams()
    if "file" in p:
        name = strict.text(p["file"], "px4.file")
        if folder is None:
            raise DroneError("px4.file: only a drone file read from disk can name one")
        path = folder / name
        if not path.is_file():
            raise DroneError(f"px4.file: no such file: {path}")
        try:
            from_file = read_parameters(path)
            base = rate_loop(from_file)
            check_geometry(from_file, params)
        except FileError as error:
            raise DroneError(f"px4.file: {error}") from None
    merged = {**base.to_px4(), **values}
    return strict.build(lambda: PX4RateParams.from_px4(merged), "px4")


RANGE_NAMES = [f.name for f in fields(Randomization)]


def _ranges(r: Any) -> Randomization:
    w = "ranges"
    base = NARROWED
    if "preset" in r:
        if r["preset"] not in PRESETS:
            raise DroneError(
                f"{w}.preset: '{r['preset']}' is not one of {', '.join(PRESETS)}"
            )
        base = PRESETS[r["preset"]]
    values = {name: getattr(base, name) for name in RANGE_NAMES}
    for name in RANGE_NAMES:
        if name in r:
            low, high = strict.vector(r[name], 2, f"{w}.{name}")
            values[name] = (float(low), float(high))
    return strict.build(lambda: Randomization(**values), w)


# ---- writing ------------------------------------------------------------------------


def _floats(values: Any) -> list:
    """Nested lists of plain floats (YAML and JSON can write them)."""
    array = np.asarray(values, dtype=float)
    return array.tolist()


def drone_to_dict(drone: Drone) -> dict[str, Any]:
    """The contents of a drone file for this drone, in the explicit form (see
    the module): `drone_from_dict` builds the same drone back."""
    params, gains, gear, hitbox = drone.profile
    inertia = np.asarray(params.inertia)
    diagonal = np.array_equal(inertia, np.diag(np.diag(inertia)))
    sources = {key: drone.sources.get(key, "not given") for key in SECTIONS}
    vehicle = {
        "source": sources["vehicle"],
        "mass": float(params.mass),
        "inertia": _floats(np.diag(inertia) if diagonal else inertia),
        "rotors": [
            {"position": _floats(r.position), "spin": "ccw" if r.spin == 1 else "cw"}
            for r in params.rotors
        ],
        "thrust_coefficient": float(params.thrust_coefficient),
        "moment_constant": float(params.moment_constant),
        "max_rotor_speed": float(params.max_rotor_speed),
        "rotor_drag_coefficient": float(params.rotor_drag_coefficient),
        "body_drag_area": _floats(params.body_drag_area),
        "motor_time_constant_up": float(params.motor_time_constant_up),
        "motor_time_constant_down": float(params.motor_time_constant_down),
        "propeller_radius": float(params.propeller_radius),
        "reference_density": float(params.reference_density),
    }
    landing_gear = {
        "source": sources["landing_gear"],
        "points": _floats(gear.points),
        "stiffness": float(gear.stiffness),
        "damping": float(gear.damping),
        "friction": float(gear.friction),
        "slip_speed": float(gear.slip_speed),
    }
    spheres = [
        {"center": _floats(c), "radius": float(r)}
        for c, r in zip(hitbox.centers, hitbox.radii, strict=True)
    ]
    rate, attitude, velocity = gains.rate, gains.attitude, gains.velocity
    gains_dict = {
        "source": sources["gains"],
        "rate": {
            "kp": _floats(rate.kp),
            "ki": _floats(rate.ki),
            "integral_limit": _floats(rate.integral_limit),
        },
        "attitude": {
            "kp": _floats(attitude.kp),
            "rate_limit": _floats(attitude.rate_limit),
        },
        "velocity": {
            "kp": _floats(velocity.kp),
            "ki": _floats(velocity.ki),
            "integral_limit": _floats(velocity.integral_limit),
            "max_tilt_deg": float(np.degrees(velocity.max_tilt)),
            "thrust_range": _floats(velocity.thrust_range),
        },
        "position": {"kp": _floats(gains.position.kp)},
    }
    ranges = {"source": sources["ranges"]}
    for name in RANGE_NAMES:
        ranges[name] = _floats(getattr(drone.ranges, name))
    return {
        "name": drone.name,
        "frame": "frd",
        "vehicle": vehicle,
        "landing_gear": landing_gear,
        "hitbox": {"source": sources["hitbox"], "spheres": spheres},
        "gains": gains_dict,
        "px4": {"source": sources["px4"], **drone.px4.to_px4()},
        "ranges": ranges,
        **({} if drone.build is None else {"build": drone.build.to_dict()}),
    }
