"""A drone put together from parts, and the drone file it becomes.

A `Recipe` says which parts and where: a frame, a motor with its propeller, a
battery and what the drone carries. `assemble` puts them together: the solids they
are, the rigid body those make, the rotors, the gains. `contents` is the drone file
(`picadero.drone`'s format), with the recipe kept in its `build` section so that the
hangar can open it again. Nothing downstream knows that a drone came from here.

Axes: FRD from the middle of the frame's plates. A part goes on a shelf, the top
plate or under the bottom one, `forward` and `right` of the centre [m].

The frame's own weight is shared out by its shapes: carbon plates and tubes weigh
their volume, and what is left up to the maker's figure (joints, screws, nylon) goes
where joints are. On a frame of tubes: a third at the arms' ends (motor mounts), a
third where the legs are, a third in the middle; on one of flat plates, all in the
middle, and its arms have the area of the maker's plans, as far out as there. The
thirds are a guess: with them the X500, loaded to the weight of PX4's
model of it, has that model's inertia within 7 % in roll and pitch, and 21 % less in
yaw.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from jineta.core import strict
from jineta.core.environment import GRAVITY
from jineta.guarnes import powertrain
from jineta.guarnes.catalog import Box, Catalog, Frame, Pack, Power, catalog
from jineta.guarnes.solids import MassProperties, Solid, mass_properties
from jineta.guarnes.tuning import (
    ATTITUDE_GAIN,
    RATE_LIMIT,
    Margins,
    design,
    margins,
    max_tilt,
    thrust_floor,
)
from jineta.jinete.multirotor import MultirotorParams, Rotor
from jineta.jinete.profiles import IRIS_GAINS
from jineta.jinete.px4 import PX4RateParams

CARBON = 1600.0  # [kg/m^3], a carbon fibre laminate in epoxy (typical)
HUB = 0.004  # [m] from the top of a motor to its propeller's middle
BLADE_HEIGHT = 0.008  # [m] a propeller's disc takes, blades and hub
SHELVES = ("top", "bottom")
BALLISTIC = 100.0  # [kg/m^2] PX4's EKF2_BCOEF default, as for the Iris and the X500
CELL = 0.07  # [m] of a box's part under one sphere of the hitbox

# PX4's order of the motors: front right, back left, front left, back right.
ARMS = ((1, 1, 1), (-1, -1, 1), (1, -1, -1), (-1, 1, -1))

LEAST_THRUST_TO_WEIGHT = 1.5
MOST_HOVER_SHARE = 0.6  # of a rotor's thrust, at the hover
CLEARANCE = 0.005  # [m] between two propellers, and from them to anything
# A propeller smaller than this share of the largest the frame takes is worth a word: it
# asks for 1 / 0.8 = 1.25 times the power to hover, at least (`_notes`). Of what the
# catalogue lets one build, the odd pairs are under 0.71 and the usual ones over 0.88.
SMALL_PROPELLER = 0.8


@dataclass(frozen=True)
class Place:
    """Where a part goes: `shelf`, and its middle forward and right [m]."""

    shelf: str = "top"
    forward: float = 0.0
    right: float = 0.0


@dataclass(frozen=True)
class Load:
    """A part of the catalogue's loads; its own name, mass [kg] and size [m] when
    they are not the catalogue's."""

    part: str
    place: Place
    name: str | None = None
    mass: float | None = None
    size: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class Recipe:
    frame: str
    pair: str
    battery: str
    battery_place: Place
    loads: tuple[Load, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """As a drone file's `build` section says it."""

        def place(p: Place) -> dict[str, Any]:
            return dict(shelf=p.shelf, forward=p.forward, right=p.right)

        loads = []
        for load in self.loads:
            own = {k: getattr(load, k) for k in ("name", "mass", "size")}
            own = {k: v for k, v in own.items() if v is not None}
            if "size" in own:
                own["size"] = list(own["size"])
            loads.append({"part": load.part, **own, **place(load.place)})
        return dict(
            frame=self.frame,
            pair=self.pair,
            battery={"part": self.battery, **place(self.battery_place)},
            loads=loads,
        )


PLACE = ["shelf", "forward", "right"]


def _place(data: dict, where: str) -> Place:
    shelf = data.get("shelf", "top")
    if shelf not in SHELVES:
        raise strict.FileError(f"{where}.shelf: '{shelf}' is not one of top, bottom")
    return Place(
        shelf,
        strict.number(data.get("forward", 0.0), f"{where}.forward"),
        strict.number(data.get("right", 0.0), f"{where}.right"),
    )


def recipe_from_dict(data: Any, where: str = "build") -> Recipe:
    """Read a `build` section strictly. Whether its parts are in the catalogue is
    `assemble`'s to say: a drone file is flown without looking there."""
    f = strict.keys(data, where, ["frame", "pair", "battery"], ["loads"])
    b = strict.keys(f["battery"], f"{where}.battery", ["part"], PLACE)
    loads = []
    for i, entry in enumerate(strict.items(f.get("loads"), f"{where}.loads")):
        w = f"{where}.loads[{i}]"
        e = strict.keys(entry, w, ["part"], ["name", "mass", "size", *PLACE])
        size = None
        if "size" in e:
            size = tuple(float(v) for v in strict.vector(e["size"], 3, f"{w}.size"))
            if not min(size) > 0.0:
                raise strict.FileError(f"{w}.size: every side must be > 0")
        loads.append(
            Load(
                strict.text(e["part"], f"{w}.part"),
                _place(e, w),
                strict.text(e["name"], f"{w}.name") if "name" in e else None,
                strict.positive(e["mass"], f"{w}.mass") if "mass" in e else None,
                size,
            )
        )
    return Recipe(
        strict.text(f["frame"], f"{where}.frame"),
        strict.text(f["pair"], f"{where}.pair"),
        strict.text(b["part"], f"{where}.battery.part"),
        _place(b, f"{where}.battery"),
        tuple(loads),
    )


@dataclass(frozen=True)
class Assembly:
    """A recipe put together (see the module). Positions from the plates' middle,
    but `params`' and `rate_loop`'s, which are the simulator's."""

    recipe: Recipe
    frame: Frame
    power: Power
    pack: Pack
    loads: tuple[Box, ...]
    solids: tuple[Solid, ...]
    body: MassProperties
    params: MultirotorParams
    rate_loop: PX4RateParams
    roll: Margins
    ground: float  # z of the floor under it [m]
    problems: tuple[str, ...]
    notes: tuple[str, ...] = ()  # worth knowing; it flies all the same

    @property
    def weight(self) -> float:
        return self.body.mass * GRAVITY

    @property
    def thrust_to_weight(self) -> float:
        return 4.0 * self.params.max_rotor_thrust / self.weight


def _pick(parts: dict, key: str, what: str) -> Any:
    if key not in parts:
        raise strict.FileError(f"build: the hangar has no {what} '{key}'")
    return parts[key]


def _shelf(frame: Frame, shelf: str) -> float:
    """z of a shelf's face."""
    face = frame.gap / 2.0 + frame.plate[2] / 2.0
    return -face if shelf == "top" else face


def _on(frame: Frame, place: Place, size, mass: float, name: str, role: str) -> Solid:
    away = size[2] / 2.0 * (-1.0 if place.shelf == "top" else 1.0)
    z = _shelf(frame, place.shelf) + away
    return Solid(name, "box", size, (place.forward, place.right, z), mass, role=role)


def _frame_solids(frame: Frame) -> list[Solid]:
    """The frame, its wiring and ESCs, and its cage: `frame.mass` + theirs."""
    length, width, thick = frame.plate
    z = frame.gap / 2.0
    solids = [Solid("Top plate", "box", frame.plate, (0.0, 0.0, -z), 0.0)]
    over = -frame.arm_height - frame.arm[1] / 2.0 - thick / 2.0  # on the arms
    for name, lower, at in (
        ("Middle", frame.middle, over),
        ("Bottom", frame.bottom, z),
    ):
        if lower is not None:
            where = (lower.forward, 0.0, at)
            solids.append(Solid(f"{name} plate", "box", lower.size, where, 0.0))
    if not frame.flat:
        solids.append(Solid("Bottom plate", "box", frame.plate, (0.0, 0.0, z), 0.0))
    ways = []  # of each arm: the middle of it and its heading
    for i, (x, y, _) in enumerate(ARMS):
        motor = frame.motor(x, y)
        tip = float(np.hypot(*motor))
        reach = tip - frame.root
        at = (*(motor * (tip + frame.root) / 2.0 / tip), -frame.arm_height)
        yaw = float(np.arctan2(motor[1], motor[0]))
        ways.append((at, yaw))
        a, b = frame.arm
        size = (reach, a, b) if frame.flat else (reach, a / 2.0, a / 2.0 - b)
        kind = "box" if frame.flat else "tube"
        solids.append(Solid(f"Arm {i + 1}", kind, size, at, 0.0, yaw, role="arm"))
        if frame.flat:
            size, at = (frame.head, frame.head, b), (*motor, -frame.arm_height)
            solids.append(Solid(f"Head {i + 1}", "box", size, at, 0.0, yaw, role="arm"))
    if frame.legs is not None:
        legs = frame.legs
        top, r, wall = z + thick / 2.0, legs.diameter / 2.0, 0.001
        foot = legs.height - legs.skid_diameter / 2.0
        for side, name in ((1, "Right"), (-1, "Left")):
            y = side * legs.half_track
            # One upright a side, under the arms' roots, slanted in the real one.
            solids.append(
                Solid(
                    f"{name} leg", "tube", (foot - top, r, r - wall),
                    (0.0, 0.75 * y, (foot + top) / 2.0), 0.0, upright=True, role="leg",
                )
            )  # fmt: skip
            r2 = legs.skid_diameter / 2.0
            solids.append(
                Solid(
                    f"{name} skid", "tube", (legs.skid, r2, r2 - wall),
                    (0.0, y, foot), 0.0, role="leg",
                )
            )  # fmt: skip
    weighed = [_weighing(s, CARBON * s.volume) for s in solids]
    rest = frame.mass - sum(s.mass for s in weighed)
    if rest < 0.0:
        raise ValueError(f"{frame.name}: its shapes weigh more than it does")
    inside = (0.6 * length, 0.6 * width, frame.gap - thick)
    third = 0.0 if frame.flat or frame.legs is None else rest / 3.0
    if third:
        d = frame.arm[0]
        weighed += [
            Solid(
                f"Mount {i + 1}", "box", (1.5 * d, 1.5 * d, d),
                (*frame.motor(x, y), -frame.arm_height), third / 4.0, role="",
            )
            for i, (x, y, _) in enumerate(ARMS)
        ]  # fmt: skip
        weighed += [
            Solid(
                f"Joint {i + 1}", "box", (d, d, d),
                (0.0, y * frame.legs.half_track, z + d), third / 4.0, role="",
            )
            for i, y in enumerate((0.5, -0.5))
        ]  # fmt: skip
        weighed += [
            Solid(
                f"Joint {i + 3}", "box", (d, d, d),
                (0.0, y * frame.legs.half_track, foot), third / 4.0, role="",
            )
            for i, y in enumerate((1.0, -1.0))
        ]  # fmt: skip
    middle_mass = rest - 2.0 * third
    weighed.append(
        Solid("Fittings", "box", inside, (0.0, 0.0, 0.0), middle_mass, role="")
    )
    weighed.append(
        Solid("Wiring", "box", inside, (0.0, 0.0, 0.0), frame.wiring, role="")
    )
    if frame.cage is not None:
        size = frame.cage.size
        at = (0.0, 0.0, _shelf(frame, "bottom") + size[2] / 2.0)
        weighed.append(Solid("Battery cage", "box", size, at, frame.cage.mass, role=""))
    if frame.escs_on_arms:
        for i, (at, yaw) in enumerate(ways):
            weighed.append(
                Solid(
                    f"ESC {i + 1}", "box", frame.esc_size, at, frame.esc_mass / 4.0,
                    yaw, role="",
                )
            )  # fmt: skip
    else:
        # On the plate over the arms.
        at = (0.0, 0.0, over - thick / 2.0 - frame.esc_size[2] / 2.0)
        weighed.append(
            Solid("ESCs", "box", frame.esc_size, at, frame.esc_mass, role="board")
        )
    return weighed


def _weighing(s: Solid, mass: float) -> Solid:
    return Solid(s.name, s.kind, s.size, s.position, mass, s.yaw, s.upright, s.role)


def assemble(recipe: Recipe, parts: Catalog | None = None) -> Assembly:
    """Put a recipe together. FileError when a part is not in the catalogue; what
    keeps the drone from flying well is in `problems`, all of it at once."""
    parts = parts or catalog()
    frame: Frame = _pick(parts.frames, recipe.frame, "frame")
    power: Power = _pick(parts.pairs, recipe.pair, "motor")
    pack: Pack = _pick(parts.batteries, recipe.battery, "battery")
    pair, battery = power.pair, pack.battery

    solids = _frame_solids(frame)
    arm_top = -frame.arm_height - frame.arm[1 if frame.flat else 0] / 2.0
    width, height = pair.motor_size
    hub = arm_top - height - HUB
    for i, (x, y, _) in enumerate(ARMS):
        at = tuple(frame.motor(x, y))
        motor = (height, width / 2.0, 0.0)
        solids.append(
            Solid(
                f"Motor {i + 1}", "tube", motor, (*at, arm_top - height / 2.0),
                pair.motor_mass, upright=True, role="motor",
            )
        )  # fmt: skip
        disc = (pair.diameter / 2.0, BLADE_HEIGHT)
        solids.append(
            Solid(
                f"Propeller {i + 1}", "blades", disc, (*at, hub), pair.propeller_mass,
                role="propeller",
            )
        )  # fmt: skip
    solids.append(
        Solid(
            parts.autopilot.name, "box", parts.autopilot.size,
            (0.0, 0.0, -frame.gap / 2.0 + frame.plate[2] / 2.0
             + parts.autopilot.size[2] / 2.0),
            parts.autopilot.mass, role="board",
        )
    )  # fmt: skip
    solids.append(
        _on(frame, recipe.battery_place, pack.size, pack.mass, pack.name, "battery")
    )
    loads = []
    for load in recipe.loads:
        part: Box = _pick(parts.loads, load.part, "load")
        box = Box(
            part.key, load.name or part.name, part.source, part.estimated,
            part.mass if load.mass is None else load.mass, load.size or part.size,
            part.look,
        )  # fmt: skip
        loads.append(box)
        solids.append(_on(frame, load.place, box.size, box.mass, box.name, "load"))

    body = mass_properties(solids)
    speed = powertrain.full_speed(pair, battery)
    lag = pair.lag(powertrain.hover_speed(pair, body.mass))
    params = MultirotorParams(
        mass=body.mass,
        inertia=body.inertia,
        rotors=tuple(
            Rotor(np.array([*frame.motor(x, y), hub]) - body.center, spin)
            for x, y, spin in ARMS
        ),
        thrust_coefficient=pair.thrust_coefficient,
        moment_constant=pair.moment_constant,
        max_rotor_speed=speed,
        rotor_drag_coefficient=(
            powertrain.ROTOR_DRAG * powertrain.DENSITY * pair.diameter**3
        ),
        body_drag_area=np.full(3, body.mass / BALLISTIC),
        motor_time_constant_up=lag,
        motor_time_constant_down=lag,
        propeller_radius=pair.diameter / 2.0,
    )
    loop = design(params)
    ground = frame.legs.height if frame.legs is not None else _shelf(frame, "bottom")
    if frame.cage is not None:
        ground += frame.cage.size[2]
    made = Assembly(
        recipe, frame, power, pack, tuple(loads), tuple(solids), body, params, loop,
        margins(params, loop), ground, (),
    )  # fmt: skip
    said = dict(problems=tuple(_problems(made)), notes=tuple(_notes(made)))
    return Assembly(**{**made.__dict__, **said})


# ---- what is wrong with it ---------------------------------------------------------


def _apart(a: Solid, b: Solid) -> bool:
    """Whether two parts' upright boxes keep clear (a hair of contact is clear)."""
    gap = np.abs(np.array(a.position) - np.array(b.position)) - a.half - b.half
    return bool(np.max(gap) > -1e-6)


def _under_blades(part: Solid, blades: Solid) -> bool:
    """Whether a box comes within `CLEARANCE` of a propeller's disc."""
    low, high = (np.array(part.position) + s * part.half for s in (-1.0, 1.0))
    hub = np.array(blades.position)
    out = np.linalg.norm(hub[:2] - np.clip(hub[:2], low[:2], high[:2]))
    tall = max(low[2] - hub[2], hub[2] - high[2]) - blades.half[2]
    return out < blades.size[0] + CLEARANCE and tall < CLEARANCE


def _between(frame: Frame) -> float:
    """How far apart the two nearest motors are [m]."""
    motors = [frame.motor(x, y) for x, y, _ in ARMS]
    return min(
        float(np.hypot(*(a - b))) for i, a in enumerate(motors) for b in motors[:i]
    )


def _problems(made: Assembly):
    """What keeps it from flying, or from being built, in words."""
    frame, pair, battery = made.frame, made.power.pair, made.pack.battery
    if pair.diameter > frame.propeller + 1e-9:
        yield (
            f"propellers: {pair.diameter / 0.0254:g} in, and the frame takes "
            f"{frame.propeller / 0.0254:g} in at most"
        )
    elif _between(frame) < pair.diameter + CLEARANCE:
        yield "propellers: neighbours touch each other"
    fewest, most = pair.cells
    if not fewest <= battery.cells <= most:
        yield (
            f"battery: {battery.cells}S, and the motor is made for {fewest}S to {most}S"
        )
    amps = powertrain.full_current(pair, battery)
    if amps / 4.0 > 1.1 * pair.max_current:
        yield (
            f"motors: {amps / 4.0:.0f} A each at full throttle, and they take "
            f"{pair.max_current:g} A"
        )
    if amps > battery.max_current:
        yield (
            f"battery: {amps:.0f} A at full throttle, and it gives "
            f"{battery.max_current:.0f} A"
        )
    ratio = made.thrust_to_weight
    if ratio < LEAST_THRUST_TO_WEIGHT:
        yield (
            f"weight: its thrust is only {ratio:.2f} times its weight "
            f"({LEAST_THRUST_TO_WEIGHT:g} at least)"
        )
    else:
        share = float(np.max(hover_shares(made.params)))
        if share > MOST_HOVER_SHARE and share > 1.15 / ratio:
            yield (
                f"balance: a motor needs {100 * share:.0f} % of its thrust just to "
                "hover; move the battery or the load"
            )
    carried = [s for s in made.solids if s.role in ("battery", "load")]
    blades = [s for s in made.solids if s.role == "propeller"]
    legs = [s for s in made.solids if s.role == "leg"]
    for i, part in enumerate(carried):
        for other in carried[i + 1 :]:
            if not _apart(part, other):
                yield f"{part.name}: it is in the same place as {other.name}"
        if any(_under_blades(part, disc) for disc in blades):
            yield f"{part.name}: a propeller would hit it"
        if part.position[2] + part.half[2] > made.ground - 1e-6:
            yield f"{part.name}: it would rest on the floor before the drone does"
        elif any(not _apart(part, leg) for leg in legs):
            yield f"{part.name}: a leg is in its place"
        half = np.array(frame.plate[:2]) / 2.0
        if np.any(np.abs(part.position[:2]) > half):
            yield f"{part.name}: its middle is off the plate"


def _notes(made: Assembly):
    """What is worth knowing of a drone that can be built and flown, in words.

    A small propeller holds the same weight with less air, thrown down faster: by
    momentum theory each rotor's power is T sqrt(T / (2 rho A)), and with the weight
    given it goes as 1 / diameter."""
    diameter, largest = made.power.pair.diameter, made.frame.propeller
    if diameter < SMALL_PROPELLER * largest:
        yield (
            f"propellers: {diameter / 0.0254:g} in is small for this frame; it flies, "
            f"but hovers on about {largest / diameter:.1f} times the power of the "
            f"{largest / 0.0254:g} in it can take"
        )


def hover_shares(params: MultirotorParams) -> np.ndarray:
    """Each rotor's share of its largest thrust, holding the drone level."""
    wanted = np.array([params.mass * GRAVITY, 0.0, 0.0, 0.0])
    return (params.allocation_inv @ wanted) / params.max_rotor_thrust


# ---- the drone file ----------------------------------------------------------------


def _digits(value: Any, digits: int = 6) -> Any:
    """Plain numbers of some significant digits, as a person would write them."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list | tuple):
        return [_digits(v, digits) for v in value]
    return float(f"{float(value):.{digits}g}") + 0.0


def _gear(made: Assembly) -> tuple[list[list[float]], float, float]:
    """The points it stands on, from the plates' middle, the damping ratio and the
    slip speed.

    Standing, a drone rocks on its feet, and two things resist it: the dampers of
    the feet, at a rate c y^2 / I (c = 2 zeta m sqrt(g / sink) for all of them, y the
    half track; the mean of y^2 where the feet behind are not as far), and their
    friction, which at small speeds is one more damper, mu m g / slip speed, on a lever
    h, the centre's height: a rate mu g / slip (1 + m h^2 / I). The simulator's RK4
    breaks beyond 2.8 / dt = 280 1/s (`jinete.contact`). A light drone on wide feet
    reaches that by the first, one on tall legs by the second: each is held to
    `MOST_ROCKING`."""
    legs, cage = made.frame.legs, made.frame.cage

    def under(x: int, y: int) -> np.ndarray:
        if legs is not None:
            return np.array([x * legs.skid / 2.0, y * legs.half_track])
        if cage is not None:
            return np.array([x * cage.size[0] / 2.0, y * cage.size[1] / 2.0])
        return made.frame.motor(x, y)

    feet = [under(x, y) for x in (1, -1) for y in (1, -1)]
    points = [[*foot, made.ground] for foot in feet]
    mass, inertia = made.body.mass, np.diag(made.body.inertia)
    from_centre = np.mean((np.array(feet) - made.body.center[:2]) ** 2, axis=0)
    rock = max(from_centre[1] / inertia[0], from_centre[0] / inertia[1])
    damper = 2.0 * mass * np.sqrt(GRAVITY / SINK) * rock
    height = made.ground - made.body.center[2]
    slide = FRICTION * GRAVITY * (1.0 + mass * height**2 / min(inertia[:2]))
    return points, min(0.5, MOST_ROCKING / damper), max(0.2, slide / MOST_ROCKING)


SINK, FRICTION = 0.001, 1.0  # [m], as the Iris and the X500
MOST_ROCKING = 130.0  # [1/s]


def _cells(size) -> list[int]:
    return [max(1, round(side / CELL)) for side in size]


def _hitbox(made: Assembly) -> dict[str, Any]:
    """Spheres over everything that can touch: one a propeller, the body, what it
    carries and the legs in boxes, and the arms between body and propellers."""
    frame = made.frame
    height = frame.gap + frame.plate[2]
    boxes = [((*frame.plate[:2], height), (0.0, 0.0, 0.0))]
    for lower in (frame.middle, frame.bottom):
        if lower is not None:
            top = -frame.arm_height - frame.arm[1] / 2.0 - lower.size[2]
            deep = height / 2.0 - top  # from the plate over the arms down
            size = (*lower.size[:2], deep)
            boxes.append((size, (lower.forward, 0.0, height / 2.0 - deep / 2.0)))
    boxes += [
        (2.0 * s.half, s.position)
        for s in made.solids
        if s.role in ("battery", "load", "leg") or s.name == "Battery cage"
    ]
    spheres = []
    # A sphere's radius covers the arm's section, and the ESC's on it.
    section = frame.arm if frame.flat else (frame.arm[0], 0.0)
    arm = float(np.hypot(*section)) / 2.0
    if frame.escs_on_arms:
        arm = max(arm, float(np.hypot(*frame.esc_size[1:])) / 2.0)
    start = float(np.hypot(*frame.plate[:2])) / 2.0
    # As far as the propeller's own sphere, which passes above the arm.
    hub = next(s for s in made.solids if s.role == "propeller").position[2]
    above = -frame.arm_height - hub + arm
    chord = max((made.power.pair.diameter / 2.0) ** 2 - above**2, 0.0)
    if frame.flat:
        start = frame.bottom.size[1] / np.sqrt(2.0)  # the plate's side
    start -= arm  # some way into the body
    for x, y, _ in ARMS:
        motor = frame.motor(x, y)
        tip = float(np.hypot(*motor))
        end = tip - float(np.sqrt(chord))
        if end > start:
            steps = int(np.ceil((end - start) / 0.04))
            radius = float(np.hypot(arm, (end - start) / steps / 2.0))
            along = start + (np.arange(steps) + 0.5) * (end - start) / steps
            spheres += [
                dict(center=_digits([*(motor * r / tip), -frame.arm_height]),
                     radius=radius)
                for r in along
            ]  # fmt: skip
    data: dict[str, Any] = {
        "rotors": {"thickness": BLADE_HEIGHT},
        "boxes": [
            dict(size=_digits(size), center=_digits(at), divisions=_cells(size))
            for size, at in boxes
        ],
    }
    if spheres:
        data["spheres"] = [
            dict(center=s["center"], radius=_digits(s["radius"])) for s in spheres
        ]
    return data


def contents(made: Assembly, name: str) -> dict[str, Any]:
    """The drone file (`picadero.drone`) of an assembly."""
    params, frame = made.params, made.frame
    names = [frame.name, made.power.name, made.pack.name, *(b.name for b in made.loads)]
    sources = [frame, made.power, made.pack, catalog().autopilot, *made.loads]
    said = "; ".join(dict.fromkeys(part.source for part in sources))
    guessed = "; ".join(
        dict.fromkeys(f"{p.name}: {p.estimated}" for p in sources if p.estimated)
    )
    points, damping, slip = _gear(made)
    loop, tuned = made.rate_loop.to_px4(), PX4RateParams().to_px4()
    kp = min(20.0, made.roll.crossover)
    feet = "skids" if frame.legs else "battery cage" if frame.cage else "arms"
    attitude, velocity = IRIS_GAINS.attitude, IRIS_GAINS.velocity
    return {
        "name": name,
        "frame": "frd",
        "center_of_mass": _digits(made.body.center),
        "vehicle": {
            "source": (
                f"built in Jineta's hangar from {', '.join(names)}, with "
                f"{catalog().autopilot.name}. {said}. Estimated: {guessed}; motors' "
                "lag, battery's resistance, rotor drag (jineta/guarnes); body drag: "
                "mass / 100 kg/m^2, PX4's default ballistic coefficient"
            ),
            "mass": _digits(params.mass),
            "inertia": _digits(np.round(params.inertia, 9)),
            "rotors": [
                {
                    "position": _digits(rotor.position + made.body.center),
                    "spin": "ccw" if rotor.spin == 1 else "cw",
                }
                for rotor in params.rotors
            ],
            "thrust_coefficient": _digits(params.thrust_coefficient),
            "moment_constant": _digits(params.moment_constant),
            "max_rotor_speed": _digits(params.max_rotor_speed),
            "rotor_drag_coefficient": _digits(params.rotor_drag_coefficient),
            "body_drag_area": _digits(params.body_drag_area),
            "motor_time_constant_up": _digits(params.motor_time_constant_up, 3),
            "motor_time_constant_down": _digits(params.motor_time_constant_down, 3),
            "propeller_radius": _digits(params.propeller_radius),
        },
        "landing_gear": {
            "source": (
                f"the {feet} of the {frame.name}; sink "
                "and friction as the X500's; damping and slip speed kept where RK4 at "
                "100 Hz is stable on the floor"
            ),
            "points": [_digits(p) for p in points],
            "sink": SINK,
            "damping_ratio": _digits(damping, 3),
            "friction": FRICTION,
            "slip_speed": _digits(slip, 3),
        },
        "hitbox": {
            "source": "the parts' outlines (jineta/guarnes/build.py)",
            **_hitbox(made),
        },
        "gains": {
            "source": (
                "the Iris's (their units do not depend on the vehicle), but the rate "
                "loop no faster than this drone's motors allow, and its attitude "
                "gain, tilt and turning rate (jineta/guarnes/tuning.py)"
            ),
            "rate": {
                "kp": _digits([kp, kp, IRIS_GAINS.rate.kp[2]], 3),
                "ki": _digits(
                    [kp * 4.0 / 3.0, kp * 4.0 / 3.0, IRIS_GAINS.rate.ki[2]], 3
                ),
                "integral_limit": _digits(IRIS_GAINS.rate.integral_limit),
            },
            "attitude": {
                "kp": [ATTITUDE_GAIN, ATTITUDE_GAIN, float(attitude.kp[2])],
                "rate_limit": [RATE_LIMIT, RATE_LIMIT, float(attitude.rate_limit[2])],
            },
            "velocity": {
                "kp": _digits(velocity.kp),
                "ki": _digits(velocity.ki),
                "integral_limit": _digits(velocity.integral_limit),
                "max_tilt_deg": max_tilt(made.roll.crossover),
                "thrust_range": [
                    _digits(thrust_floor(made.thrust_to_weight), 3),
                    float(velocity.thrust_range[1]),
                ],
            },
        },
        "px4": {
            "source": (
                "designed, not flown: the fastest rate loop with a gain margin of 3 "
                "and a phase margin of 50 degrees (jineta/guarnes/tuning.py); tune a "
                "real drone's before flying it"
            ),
            **{key: loop[key] for key in loop if loop[key] != tuned[key]},
        },
        "ranges": {
            "source": (
                "the narrowed ranges of phase 14b; the largest speed is a full "
                "battery's, and 0.9 of it is left with "
                f"{100 * _left(made):.0f} % of the charge"
            ),
            "preset": "narrowed",
        },
        "build": made.recipe.to_dict(),
    }


def _left(made: Assembly) -> float:
    return powertrain.charge_left_at(made.power.pair, made.pack.battery, 0.9)


def drone_yaml(data: dict[str, Any], comments: str = "") -> str:
    """The text of a drone file with these contents, after `comments`."""
    body = yaml.safe_dump(
        data, sort_keys=False, allow_unicode=True, default_flow_style=None, width=100
    )
    return (comments.rstrip() + "\n\n" if comments.strip() else "") + body
