"""The hangar's questions (phase 22): what the page asks while a drone is being
put together from parts in 3D.

As the course editor's (`estribo.editor`), they change nothing in the app: the page
keeps the drone being built, a recipe (`guarnes.build`), and asks here for all that
needs the simulator: where every part is, what the drone weighs and can do, what is
wrong with it, the text of its file. The page draws the answers and works out no
number of its own.

    hangar:parts    the catalogue: what there is to choose from, and what it is
    hangar:open     {text} -> the recipe in a drone file, its name and comments, and
                    the sections somebody changed by hand; recipe null: the file was
                    not made here
    hangar:judge    {name, recipe, comments} -> the file's text, the solids to draw,
                    the numbers, every problem, what is estimated, what fits
"""

from functools import lru_cache
from typing import Any

import numpy as np
import yaml

from estribo.editor import first_comments
from jineta.core import strict
from jineta.guarnes import powertrain
from jineta.guarnes.build import (
    Assembly,
    assemble,
    contents,
    drone_yaml,
    recipe_from_dict,
)
from jineta.guarnes.catalog import Frame, Pack, Power, catalog
from jineta.jinete.px4 import hover_thrust
from jineta.picadero.drone import drone_from_dict

BY_HAND = 2e-3  # a file's number this far from the parts' is somebody's


# ---- the catalogue -----------------------------------------------------------------


def _facts(part: Any) -> str:
    """A part in a line, as its shelf in a shop would say it."""
    if isinstance(part, Frame):
        return (
            f"{part.wheelbase * 1000:.0f} mm, {part.mass * 1000:.0f} g, "
            f"up to {part.propeller / 0.0254:g} in"
        )
    if isinstance(part, Power):
        pair = part.pair
        most = pair.full.grams / 1000.0
        cells = "-".join(str(c) for c in dict.fromkeys(pair.cells))
        return f"{pair.diameter / 0.0254:g} in, {cells}S, {most:.2f} kg of thrust each"
    if isinstance(part, Pack):
        battery = part.battery
        return f"{battery.cells}S {battery.capacity:g} Ah, {part.mass * 1000:.0f} g"
    return f"{part.mass * 1000:.0f} g, " + " x ".join(
        f"{side * 1000:.0f}" for side in part.size
    ) + " mm"  # fmt: skip


def _shown(part: Any) -> dict[str, Any]:
    return dict(
        key=part.key,
        name=part.name,
        facts=_facts(part),
        source=part.source,
        estimated=part.estimated,
    )


def parts(app, arg) -> dict[str, Any]:
    stock = catalog()
    return dict(
        frames=[_shown(p) for p in stock.frames.values()],
        pairs=[_shown(p) for p in stock.pairs.values()],
        batteries=[_shown(p) for p in stock.batteries.values()],
        loads=[
            {**_shown(p), "mass": p.mass, "size": list(p.size)}
            for p in stock.loads.values()
        ],
        builds=[
            dict(name=name, recipe=recipe_from_dict(build).to_dict())
            for name, build in stock.builds.items()
        ],
    )


# ---- a file ------------------------------------------------------------------------


def _same(a: Any, b: Any) -> bool:
    """Whether two values of a file say the same, but for the last digits."""
    if isinstance(a, dict) and isinstance(b, dict):
        keys = {*a, *b} - {"source"}
        return all(k in a and k in b and _same(a[k], b[k]) for k in keys)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    numbers = [isinstance(v, int | float) and not isinstance(v, bool) for v in (a, b)]
    if all(numbers):
        return bool(np.isclose(a, b, rtol=BY_HAND, atol=1e-6))
    return a == b


def open_text(app, arg) -> dict[str, Any]:
    text = arg["text"]
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Not valid YAML: {error}") from None
    if not isinstance(data, dict) or "build" not in data:
        return dict(recipe=None)
    name = strict.text(data.get("name"), "name")
    recipe = recipe_from_dict(data["build"])
    made = contents(assemble(recipe), name)
    changed = [key for key in made if not _same(data.get(key), made[key])]
    return dict(
        recipe=recipe.to_dict(),
        name=name,
        comments=first_comments(text),
        by_hand=changed,
    )


# ---- a drone -----------------------------------------------------------------------


def _numbers(made: Assembly) -> list[dict[str, str]]:
    """What the drone is like, in the order one asks: label, value and what it
    means."""
    pair, battery, params = made.power.pair, made.pack.battery, made.params
    minutes = powertrain.hover_minutes(pair, battery, made.body.mass)
    amps = powertrain.full_current(pair, battery)
    front, right, down = (round(1000.0 * v) for v in made.body.center)
    inertia = 1000.0 * np.diag(made.body.inertia)
    left = powertrain.charge_left_at(pair, battery, 0.9)

    def row(label: str, value: str, about: str) -> dict[str, str]:
        return dict(label=label, value=value, about=about)

    return [
        row("Weight", f"{1000 * made.body.mass:.0f} g", "Everything in the list below"),
        row(
            "Thrust / weight",
            f"{made.thrust_to_weight:.2f}",
            "All motors at full throttle on a full battery, sagging. Under 2 it is "
            "slow to climb and to stop; the bundled X500 has 1.69",
        ),
        row(
            "Hover thrust",
            f"{100 * hover_thrust(params):.0f} %",
            "Of the full thrust, just to stay up (PX4's MPC_THR_HOVER)",
        ),
        row(
            "Hover time",
            "not measured" if np.isnan(minutes) else f"{minutes:.0f} min",
            "Down to 20 % of the charge, from the maker's bench test. Not measured: "
            "the bench did not go down to so little thrust",
        ),
        row(
            "Full throttle",
            f"{amps:.0f} A of {battery.max_current:.0f}",
            f"What the motors draw, and what the battery gives. 90 % of the largest "
            f"speed is left until {100 * left:.0f} % of the charge",
        ),
        row(
            "Motor lag",
            f"{1000 * params.motor_time_constant_up:.0f} ms",
            "How long a motor takes to follow (estimated). It sets how fast the "
            "drone can tilt",
        ),
        row(
            "Centre of mass",
            f"{front}, {right}, {down} mm",
            "Forward, right and down from the middle of the plates",
        ),
        row(
            "Inertia",
            f"{inertia[0]:.3g}, {inertia[1]:.3g}, {inertia[2]:.3g} g m²",
            "Roll, pitch and yaw: how hard it is to turn",
        ),
    ]


def _weights(made: Assembly) -> list[dict[str, Any]]:
    """The parts and what they weigh [g], as one would pack them."""
    pair, frame = made.power.pair, made.frame
    rows = [
        ("frame", frame.name, frame.mass),
        ("pair", "4 motors", 4 * pair.motor_mass),
        ("pair", "4 propellers", 4 * pair.propeller_mass),
        ("frame", "ESCs", frame.esc_mass),
        ("frame", "Wiring", frame.wiring),
        ("board", catalog().autopilot.name, catalog().autopilot.mass),
        ("battery", made.pack.name, made.pack.mass),
        *((f"load{i}", box.name, box.mass) for i, box in enumerate(made.loads)),
    ]
    return [dict(ref=ref, name=name, grams=1000.0 * kg) for ref, name, kg in rows]


def _solids(made: Assembly) -> list[dict[str, Any]]:
    """What the page draws; the weights without a shape of their own, not."""
    drawn, loads = [], 0
    for solid in made.solids:
        ref = solid.role
        if ref == "load":
            ref, loads = f"load{loads}", loads + 1
        if ref:
            drawn.append(
                dict(
                    ref=ref,
                    name=solid.name,
                    kind=solid.kind,
                    size=[float(v) for v in solid.size],
                    at=[float(v) for v in solid.position],
                    yaw=float(solid.yaw),
                    upright=solid.upright,
                )
            )
    return drawn


def _wrong(made: Assembly) -> list[str]:
    """The refs of the parts a problem is about, to mark them."""
    refs = {"propellers": "pair", "motors": "pair", "battery": "battery"}
    refs[made.pack.name] = "battery"
    names = [*refs.items()]
    names += [(box.name, f"load{i}") for i, box in enumerate(made.loads)]
    found = [
        ref
        for problem in made.problems
        for name, ref in names
        if problem.startswith(name + ": ") or problem.endswith(" as " + name)
    ]
    return list(dict.fromkeys(found))


@lru_cache(maxsize=1)
def _suits(frame: Frame, power: Power) -> dict[str, list[str]]:
    """The motors whose propellers fit the frame, and the batteries whose cells
    are the motor's: the page dims the others."""
    fewest, most = power.pair.cells
    stock = catalog()
    return dict(
        pairs=[
            key
            for key, other in stock.pairs.items()
            if other.pair.diameter <= frame.propeller + 1e-9
        ],
        batteries=[
            key
            for key, pack in stock.batteries.items()
            if fewest <= pack.battery.cells <= most
        ],
    )


def judge(app, arg) -> dict[str, Any]:
    """The drone of a recipe: put together, weighed, written and read back."""
    name = strict.text(arg["name"], "name")
    made = assemble(recipe_from_dict(arg["recipe"], "recipe"))
    data = contents(made, name)
    drone_from_dict(data)  # as Fly and a training will read it
    sources = [made.frame, made.power, made.pack, *made.loads]
    return dict(
        text=drone_yaml(data, arg.get("comments", "")),
        solids=_solids(made),
        ground=float(made.ground),
        center=[float(v) for v in made.body.center],
        plate=[float(v) for v in made.frame.plate[:2]],
        reach=float(made.frame.wheelbase / 2 + made.power.pair.diameter / 2),
        numbers=_numbers(made),
        weights=_weights(made),
        problems=list(made.problems),
        wrong=_wrong(made),
        estimated=[
            *dict.fromkeys(f"{p.name}: {p.estimated}" for p in sources if p.estimated),
            "Motor lag, the battery's resistance, rotor and body drag",
        ],
        suits=_suits(made.frame, made.power),
    )


QUESTIONS = {
    "hangar:parts": parts,
    "hangar:open": open_text,
    "hangar:judge": judge,
}
