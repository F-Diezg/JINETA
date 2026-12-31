"""What a drone built from parts looks like (phase 22b).

The page draws a motor, a propeller or a frame by code, from sizes: this module says
which. They are of two kinds. Those the physics has (a motor's diameter, where each
part is) are taken from the `Assembly`, so what is drawn is what is flown. The others
(how many spokes a bell has, where a plate is cut, a colour) are in the catalogue's
`look` of each part, with the source of each, and nothing but the page uses them: a
drone weighs, turns and flies the same whatever its `look` says (tested).

    look_of(assembly) -> plain data, [m], FRD from the middle of the frame's plates

A frame's `look`:
    plates: top, bottom and, on a flat frame, the middle one above the arms. Each is
        cut from a sheet, the same on its right and on its left, so only the right is
        written [mm: forward, right]:
        outline: its corners from front to back, [forward, right, radius];
        holes: [forward, right, diameter]; slots: [from, to, width] ([5 numbers]);
        openings: corners as the outline's, of an opening across the middle;
        cuts: corners of an opening on the right, repeated on the left;
        trusses: [forward, length, width, web]: a rectangle left with a cross in it.
    mount (tubes): what holds the motor, [length, width, sleeve on the tube], and what
        is under the motor (`top`: nylon or carbon); joints: the colours in front and
        behind; foam: the colour of the rings on the skids, null without them;
        board: a plate that is a circuit board (optional).
    arm_root (flat): how wide an arm is near its root.
A motor's: `height`, its thread included, where it has one (up to the propeller it is
    the physics'); stator (diameter, height); poles (coils, magnets); shaft; spokes;
    base (lobes or disc); the colours of its shell and of its ring.
A propeller's: pitch [in], blades, chord (its widest, over the radius), fix (nut,
    self: it is its own nut, or plate), made (plastic or carbon), colour.
"""

from typing import TYPE_CHECKING, Any

from jineta.core import strict

if TYPE_CHECKING:
    from jineta.guarnes.build import Assembly

MM, INCH = 1e-3, 0.0254
PLATES = ("top", "middle", "bottom")
CORNERS = ("outline", "openings", "cuts")
ROWS = {"holes": 3, "slots": 5, "trusses": 4}
DIGITS = 6  # [m] a micrometre


# ---- the catalogue's `look` ----------------------------------------------------------


def _colour(value: Any, where: str) -> str:
    """Six hexadecimal digits, as a page writes a colour. YAML reads "147000" as a
    number: written back."""
    text = f"{value:06d}" if isinstance(value, int) else str(value)
    if len(text) != 6 or any(c not in "0123456789abcdef" for c in text):
        raise strict.FileError(f"{where}: '{value}' is not a colour (rrggbb)")
    return text


def _one_of(value: Any, options: tuple[str, ...], where: str) -> str:
    if value not in options:
        raise strict.FileError(f"{where}: must be one of {', '.join(options)}")
    return value


def _about(f: dict, where: str) -> None:
    strict.text(f["source"], f"{where}.source")


def _row(value: Any, count: int, where: str) -> list[float]:
    return [float(v) * MM for v in strict.vector(value, count, where)]


def _corners(value: Any, where: str) -> list[list[float]]:
    rows = strict.items(value, where, least=2)
    corners = [_row(row, 3, f"{where}[{i}]") for i, row in enumerate(rows)]
    if any(y < 0.0 or r < 0.0 for _, y, r in corners):
        raise strict.FileError(f"{where}: only its right side is written")
    return corners


def _plate(data: Any, where: str) -> dict[str, Any]:
    f = strict.keys(data, where, ["outline"], ["openings", "cuts", *ROWS])
    plate: dict[str, Any] = dict(outline=_corners(f["outline"], f"{where}.outline"))
    for name in ("openings", "cuts"):
        shapes = strict.items(f.get(name), f"{where}.{name}")
        plate[name] = [
            _corners(shape, f"{where}.{name}[{i}]") for i, shape in enumerate(shapes)
        ]
    for name, count in ROWS.items():
        rows = strict.items(f.get(name), f"{where}.{name}")
        plate[name] = [
            _row(row, count, f"{where}.{name}[{i}]") for i, row in enumerate(rows)
        ]
    return plate


def read_frame(data: Any, where: str, flat: bool) -> dict[str, Any]:
    """A frame's `look`, read strictly, in metres."""
    own = ["arm_root"] if flat else ["mount", "joints", "foam"]
    f = strict.keys(data, where, ["source", "plates", *own], ["estimated", "board"])
    _about(f, where)
    names = list(PLATES) if flat else ["top", "bottom"]
    given = strict.keys(f["plates"], f"{where}.plates", names)
    look: dict[str, Any] = dict(
        plates={n: _plate(given[n], f"{where}.plates.{n}") for n in names},
        board=None
        if f.get("board") is None
        else _one_of(f["board"], PLATES, f"{where}.board"),
    )
    if flat:
        look["arm_root"] = strict.positive(f["arm_root"], f"{where}.arm_root") * MM
        return look
    w = f"{where}.mount"
    mount = strict.keys(f["mount"], w, ["length", "width", "sleeve", "top"])
    sizes = {n: strict.positive(mount[n], f"{w}.{n}") * MM for n in list(mount)[:3]}
    look["mount"] = {
        **sizes, "top": _one_of(mount["top"], ("nylon", "carbon"), f"{w}.top")
    }  # fmt: skip
    joints = strict.keys(f["joints"], f"{where}.joints", ["front", "back"])
    look["joints"] = {
        end: _colour(joints[end], f"{where}.joints.{end}") for end in ("front", "back")
    }
    foam = f["foam"]
    look["foam"] = None if foam is None else _colour(foam, f"{where}.foam")
    return look


def read_pair(data: Any, where: str) -> dict[str, Any]:
    """A motor's and its propeller's `look`, read strictly, in metres."""
    f = strict.keys(data, where, ["source", "motor", "propeller"], ["estimated"])
    _about(f, where)
    w = f"{where}.motor"
    m = strict.keys(
        f["motor"], w,
        ["stator", "poles", "shaft", "spokes", "base", "shell", "ring"], ["height"],
    )  # fmt: skip
    coils, magnets = strict.vector(m["poles"], 2, f"{w}.poles")
    motor = dict(
        stator=_row(m["stator"], 2, f"{w}.stator"),
        poles=[int(coils), int(magnets)],
        shaft=strict.positive(m["shaft"], f"{w}.shaft") * MM,
        spokes=strict.integer(m["spokes"], f"{w}.spokes", least=2),
        base=_one_of(m["base"], ("lobes", "disc"), f"{w}.base"),
        shell=_colour(m["shell"], f"{w}.shell"),
        ring=_colour(m["ring"], f"{w}.ring"),
    )
    if "height" in m:
        motor["height"] = strict.positive(m["height"], f"{w}.height") * MM
    w = f"{where}.propeller"
    p = strict.keys(
        f["propeller"], w, ["pitch", "blades", "chord", "fix", "made", "colour"]
    )
    propeller = dict(
        pitch=strict.positive(p["pitch"], f"{w}.pitch") * INCH,
        blades=strict.integer(p["blades"], f"{w}.blades", least=2),
        chord=strict.positive(p["chord"], f"{w}.chord"),
        fix=_one_of(p["fix"], ("nut", "self", "plate"), f"{w}.fix"),
        made=_one_of(p["made"], ("plastic", "carbon"), f"{w}.made"),
        colour=_colour(p["colour"], f"{w}.colour"),
    )
    return dict(motor=motor, propeller=propeller)


# ---- a drone -------------------------------------------------------------------------


def _tidy(value: Any) -> Any:
    """Plain numbers to the micrometre."""
    if isinstance(value, dict):
        return {k: _tidy(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_tidy(v) for v in value]
    if isinstance(value, float):  # numpy's too
        return round(float(value), DIGITS) + 0.0
    return value


def look_of(made: "Assembly") -> dict[str, Any]:
    """What to draw of a drone put together (see the module)."""
    frame, pair, pack = made.frame, made.power.pair, made.pack
    of: dict[str, list] = {}
    for solid in made.solids:
        of.setdefault(solid.role, []).append(solid)
    diameter, body = pair.motor_size  # up to where the propeller sits
    seen = made.power.look
    motor = {**dict(diameter=diameter, body=body, height=body), **seen["motor"]}
    propeller = dict(diameter=pair.diameter, **seen["propeller"])
    rotors = []
    for m, blades, rotor in zip(
        of["motor"], of["propeller"], made.params.rotors, strict=True
    ):
        x, y, z = m.position
        rotors.append(
            dict(
                at=[x, y, z + body / 2.0],  # the arm's face the motor stands on
                hub=blades.position[2],  # where the simulator has the propeller
                spin=int(rotor.spin),
            )
        )
    boards = {solid.name: solid for solid in of["board"]}
    esc = boards.pop("ESCs", None)
    (autopilot,) = boards.values()

    def box(solid: Any, **more: Any) -> dict[str, Any]:
        return dict(size=list(solid.size), at=list(solid.position), **more)

    legs = frame.legs
    return _tidy(
        dict(
            center=[float(v) for v in made.body.center],
            ground=made.ground,
            frame=dict(
                flat=frame.flat,
                plate=list(frame.plate),
                gap=frame.gap,
                arm=list(frame.arm),
                root=frame.root,
                arm_height=frame.arm_height,
                legs=None
                if legs is None
                else dict(
                    height=legs.height,
                    half_track=legs.half_track,
                    skid=legs.skid,
                    diameter=legs.diameter,
                    skid_diameter=legs.skid_diameter,
                ),
                **({} if frame.cage is None else dict(cage=list(frame.cage.size))),
                **frame.look,
            ),
            motor=motor,
            propeller=propeller,
            rotors=rotors,
            autopilot=box(autopilot),
            esc=None if esc is None else box(esc),
            battery=box(
                of["battery"][0],
                label=f"{pack.battery.cells}S {1000 * pack.battery.capacity:.0f} mAh",
            ),
            loads=[
                box(solid, kind=part.look)
                for solid, part in zip(of.get("load", []), made.loads, strict=True)
            ],
        )
    )
