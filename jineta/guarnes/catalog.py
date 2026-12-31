"""The hangar's parts: `catalog.yaml`, read strictly and turned into SI units.

The list is short on purpose. Every part says where its numbers come from
(`source`), and what of it is estimated because nobody publishes it (`estimated`).
A motor is offered only with a propeller its maker tested on it: a thrust here is a
thrust somebody measured. A part's `look` is for drawing it (`guarnes.look`): no number
of the drone comes from there.
"""

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from jineta.core import strict
from jineta.guarnes.battery import Battery
from jineta.guarnes.look import read_frame, read_pair
from jineta.guarnes.powertrain import Pair, Row

MM, G, INCH = 1e-3, 1e-3, 0.0254
Size = tuple[float, float, float]


@dataclass(frozen=True)
class Part:
    """What every part has: its key in the catalogue, its name, where its numbers
    come from and what of them is estimated ("" when nothing is)."""

    key: str
    name: str
    source: str
    estimated: str = ""


@dataclass(frozen=True)
class Legs:
    """Two skids along x, `half_track` to each side and `height` below the plates'
    middle, on one upright tube each [m]."""

    height: float
    half_track: float
    skid: float
    diameter: float
    skid_diameter: float


@dataclass(frozen=True)
class Plate:
    """A plate under the arms of a flat frame or over them: its size, and how far
    ahead of the middle its own is [m]."""

    size: Size
    forward: float


@dataclass(frozen=True)
class Cage:
    """What holds the battery under a flat frame, and the drone stands on: a box
    without its sides, its top under the bottom plate [m], and what it weighs [kg]."""

    size: Size
    mass: float


@dataclass(frozen=True)
class Frame(Part):
    """A quadrotor in X [m, kg]. `plate`: the top one, and the bottom one of a frame of
    tubes; `gap`: between the middles of the outer two. `arm`: (outer diameter, wall)
    of a tube or (width, thickness) of a flat one (`flat`), from `root` out of the
    middle to under its motor, where a flat one has a square head of side `head`;
    `arm_height`: its middle above the plates'. `motors`: forward (or back) and aside
    of the middle, those in front and those behind.

    A flat frame (phase 22c) holds its arms between two plates, `middle` over them and
    `bottom` under them; it stands on its arms or, with a `cage` (phase 23), on it."""

    inches: float = 0.0
    wheelbase: float = 0.0
    motors: tuple[tuple[float, float], tuple[float, float]] = ((0.0, 0.0),) * 2
    mass: float = 0.0
    propeller: float = 0.0  # the largest diameter
    plate: Size = (0.0, 0.0, 0.0)
    middle: Plate | None = None
    bottom: Plate | None = None
    gap: float = 0.0
    arm: tuple[float, float] = (0.0, 0.0)
    flat: bool = False
    root: float = 0.0
    head: float = 0.0
    arm_height: float = 0.0
    legs: Legs | None = None
    cage: Cage | None = None
    esc_mass: float = 0.0  # all of them
    esc_size: Size = (0.0, 0.0, 0.0)
    escs_on_arms: bool = False
    wiring: float = 0.0
    look: dict = field(default_factory=dict, compare=False, repr=False)

    def motor(self, x: int, y: int) -> np.ndarray:
        """Where the motor ahead (x = 1) or behind (-1), on the right (y = 1) or on
        the left (-1), is: [forward, right] of the middle."""
        return np.array([x, y]) * self.motors[0 if x > 0 else 1]


@dataclass(frozen=True)
class Box(Part):
    """Something carried: an autopilot, a computer, a load [kg, m]. `look`: what it is
    drawn as, "box" or "computer"."""

    mass: float = 0.0
    size: Size = (0.0, 0.0, 0.0)
    look: str = "box"


@dataclass(frozen=True)
class Pack(Box):
    battery: Battery = field(default_factory=lambda: Battery(1, 1.0, 1.0))


@dataclass(frozen=True)
class Power(Part):
    pair: Pair = None  # type: ignore[assignment]
    look: dict = field(default_factory=dict, compare=False, repr=False)


@dataclass(frozen=True)
class Catalog:
    frames: dict[str, Frame]
    pairs: dict[str, Power]
    batteries: dict[str, Pack]
    loads: dict[str, Box]
    autopilot: Box
    builds: dict[str, Any]


def _size(value: Any, where: str, unit: float = MM) -> Size:
    x, y, z = strict.vector(value, 3, where) * unit
    if not min(x, y, z) > 0.0:
        raise strict.FileError(f"{where}: every side must be > 0")
    return float(x), float(y), float(z)


def _about(key: str, data: dict, where: str) -> dict[str, str]:
    return dict(
        key=key,
        name=strict.text(data["name"], f"{where}.name"),
        source=strict.text(data["source"], f"{where}.source"),
        estimated=str(data.get("estimated", "")),
    )


ABOUT = ["name", "source"]


def _motors(given: Any, wheelbase: float, where: str) -> tuple:
    """The motors in front and behind, [forward, aside] each: a square when they are
    not given, and as far from the middle as the maker's wheelbase says when they
    are."""
    if given is None:
        side = wheelbase / 2.0 / np.sqrt(2.0)
        return ((side, side),) * 2
    f = strict.keys(given, where, ["front", "back"])
    pairs = []
    for end in ("front", "back"):
        x, y = strict.vector(f[end], 2, f"{where}.{end}") * MM
        if not (min(x, y) > 0.0 and abs(np.hypot(x, y) * 2.0 / wheelbase - 1) < 0.01):
            raise strict.FileError(
                f"{where}.{end}: must be positive and half a wheelbase from the middle"
            )
        pairs.append((float(x), float(y)))
    return tuple(pairs)


def _plate(data: Any, thickness: float, where: str) -> Plate:
    f = strict.keys(data, where, ["size", "forward"])
    length, width = strict.vector(f["size"], 2, f"{where}.size") * MM
    if not min(length, width) > 0.0:
        raise strict.FileError(f"{where}.size: every side must be > 0")
    forward = strict.number(f["forward"], f"{where}.forward") * MM
    return Plate((float(length), float(width), thickness), forward)


def _frame(key: str, data: Any) -> Frame:
    w = f"frames.{key}"
    f = strict.keys(
        data,
        w,
        [*ABOUT, "inches", "wheelbase", "mass", "propeller", "plates", "arm",
         "arm_height", "legs", "escs", "wiring", "look"],
        ["estimated", "motors", "cage"],
    )  # fmt: skip
    flat = "width" in f["arm"]
    lower = ["middle", "bottom"] if flat else []
    plates = strict.keys(
        f["plates"], f"{w}.plates", ["size", "thickness", "gap", *lower]
    )
    length, width = strict.vector(plates["size"], 2, f"{w}.plates.size") * MM
    section = ["width", "thickness"] if flat else ["diameter", "wall"]
    more = ["root", "head"] if flat else []
    given = strict.keys(f["arm"], f"{w}.arm", [*section, *more])
    arm = {n: strict.positive(given[n], f"{w}.arm.{n}") * MM for n in given}
    legs = None
    if f["legs"] is not None:
        names = ["height", "half_track", "skid", "diameter", "skid_diameter"]
        given = strict.keys(f["legs"], f"{w}.legs", names)
        legs = Legs(*(strict.positive(given[n], f"{w}.legs.{n}") * MM for n in names))
    cage = None
    if f.get("cage") is not None:
        if not flat or legs is not None:
            raise strict.FileError(f"{w}.cage: only under a flat frame without legs")
        given = strict.keys(f["cage"], f"{w}.cage", ["size", "mass"])
        cage = Cage(
            _size(given["size"], f"{w}.cage.size"),
            strict.positive(given["mass"], f"{w}.cage.mass") * G,
        )
    escs = strict.keys(f["escs"], f"{w}.escs", ["mass", "size", "where"])
    if escs["where"] not in ("arms", "centre"):
        raise strict.FileError(f"{w}.escs.where: must be arms or centre")

    def positive(name: str) -> float:
        return strict.positive(f[name], f"{w}.{name}")

    thickness = strict.positive(plates["thickness"], f"{w}.plates.thickness") * MM
    wheelbase = positive("wheelbase") * MM
    return Frame(
        **_about(key, f, w),
        inches=positive("inches"),
        wheelbase=wheelbase,
        motors=_motors(f.get("motors"), wheelbase, f"{w}.motors"),
        mass=positive("mass") * G,
        propeller=positive("propeller") * INCH,
        plate=(float(length), float(width), thickness),
        **{n: _plate(plates[n], thickness, f"{w}.plates.{n}") for n in lower},
        gap=strict.positive(plates["gap"], f"{w}.plates.gap") * MM,
        arm=(arm[section[0]], arm[section[1]]),
        flat=flat,
        root=arm.get("root", 0.3 * float(min(length, width))),
        head=arm.get("head", 0.0),
        arm_height=strict.number(f["arm_height"], f"{w}.arm_height") * MM,
        legs=legs,
        cage=cage,
        esc_mass=strict.positive(escs["mass"], f"{w}.escs.mass") * G,
        esc_size=_size(escs["size"], f"{w}.escs.size"),
        escs_on_arms=escs["where"] == "arms",
        wiring=positive("wiring") * G,
        look=read_frame(f["look"], f"{w}.look", flat),
    )


def _pair(key: str, data: Any) -> Power:
    w = f"pairs.{key}"
    f = strict.keys(
        data, w, [*ABOUT, "motor", "propeller", "bench", "look"], ["estimated"]
    )
    m = strict.keys(
        f["motor"],
        f"{w}.motor",
        ["kv", "winding", "no_load", "max_current", "cells", "mass", "size"],
    )
    p = strict.keys(f["propeller"], f"{w}.propeller", ["inches", "mass"])
    rows = []
    for i, row in enumerate(strict.items(f["bench"], f"{w}.bench", least=2)):
        if not isinstance(row, list) or len(row) not in (5, 6):
            raise strict.FileError(f"{w}.bench[{i}]: must have 5 or 6 numbers")
        values = [strict.positive(v, f"{w}.bench[{i}]") for v in row]
        rows.append(Row(values[0] / 100.0, *values[1:]))
    fewest, most = strict.vector(m["cells"], 2, f"{w}.motor.cells")
    diameter, height = strict.vector(m["size"], 2, f"{w}.motor.size") * MM
    pair = strict.build(
        lambda: Pair(
            kv=strict.positive(m["kv"], f"{w}.motor.kv"),
            winding=strict.positive(m["winding"], f"{w}.motor.winding"),
            no_load=strict.non_negative(m["no_load"], f"{w}.motor.no_load"),
            max_current=strict.positive(m["max_current"], f"{w}.motor.max_current"),
            cells=(int(fewest), int(most)),
            motor_mass=strict.positive(m["mass"], f"{w}.motor.mass") * G,
            motor_size=(float(diameter), float(height)),
            diameter=strict.positive(p["inches"], f"{w}.propeller.inches") * INCH,
            propeller_mass=strict.positive(p["mass"], f"{w}.propeller.mass") * G,
            bench=tuple(rows),
        ),
        w,
    )
    return Power(**_about(key, f, w), pair=pair, look=read_pair(f["look"], f"{w}.look"))


def _pack(key: str, data: Any) -> Pack:
    w = f"batteries.{key}"
    f = strict.keys(data, w, [*ABOUT, "cells", "capacity", "rating", "mass", "size"])
    return Pack(
        **_about(key, f, w),
        mass=strict.positive(f["mass"], f"{w}.mass") * G,
        size=_size(f["size"], f"{w}.size"),
        battery=Battery(
            strict.integer(f["cells"], f"{w}.cells", least=1),
            strict.positive(f["capacity"], f"{w}.capacity") * 1e-3,
            strict.positive(f["rating"], f"{w}.rating"),
        ),
    )


def _box(key: str, data: Any, where: str) -> Box:
    f = strict.keys(data, where, [*ABOUT, "mass", "size"], ["estimated", "look"])
    if f.get("look", "box") not in ("box", "computer"):
        raise strict.FileError(f"{where}.look: must be box or computer")
    return Box(
        **_about(key, f, where),
        mass=strict.positive(f["mass"], f"{where}.mass") * G,
        size=_size(f["size"], f"{where}.size"),
        look=f.get("look", "box"),
    )


def read_catalog(data: Any) -> Catalog:
    """The parts of a catalogue's contents; FileError says what is wrong."""
    lists = ["frames", "pairs", "batteries", "loads", "autopilot", "builds"]
    f = strict.keys(data, "catalog", lists)
    return Catalog(
        frames={k: _frame(k, v) for k, v in f["frames"].items()},
        pairs={k: _pair(k, v) for k, v in f["pairs"].items()},
        batteries={k: _pack(k, v) for k, v in f["batteries"].items()},
        loads={k: _box(k, v, f"loads.{k}") for k, v in f["loads"].items()},
        autopilot=_box("autopilot", f["autopilot"], "autopilot"),
        builds=f["builds"],
    )


@cache
def catalog() -> Catalog:
    """The one that comes with Jineta."""
    path = Path(__file__).with_name("catalog.yaml")
    return read_catalog(yaml.safe_load(path.read_text(encoding="utf-8")))
