"""The library of drones (phase 23): those that come with Jineta, side by side.

`drones/` has their files, which fly and train as any other; `library.yaml`, beside this
module, what a file does not say (what each is for, where each number comes from); and
`library_flights.json`, how each flew when it was measured (`tools/measure_library.py`).

    python -m taller library            # all of them, compared

A number compared always says its origin, one of `ORIGINS`: a thrust that somebody put
on a bench and one that was reckoned here should not look the same.
"""

import json
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from jineta.core import strict
from jineta.core.environment import GRAVITY
from jineta.picadero.drone import Drone, load_drone

HERE = Path(__file__).resolve().parent
DRONES = HERE.parent / "drones"
ORIGINS = ("published", "measured", "model", "estimated", "calculated")
FLOWN = "simulated"  # the origin of a lap: the simulator's
COMPARED = ("mass", "size", "thrust", "lag", "inertia")  # what an entry says of


@dataclass(frozen=True)
class Entry:
    """A drone of the library. `hangar`: why it cannot be opened there ("": it can)."""

    file: str
    use: str
    page: str
    origins: dict[str, str] = field(hash=False)
    hangar: str = ""
    note: str = ""

    @property
    def key(self) -> str:
        return Path(self.file).stem


def read_library(data: Any) -> tuple[Entry, ...]:
    """The entries of a library's contents, read strictly."""
    entries = []
    for i, item in enumerate(strict.items(data, "library", least=1)):
        w = f"library[{i}]"
        f = strict.keys(item, w, ["file", "use", "page", "origins"], ["hangar", "note"])
        origins = strict.keys(f["origins"], f"{w}.origins", list(COMPARED))
        for name, origin in origins.items():
            if origin not in ORIGINS:
                raise strict.FileError(
                    f"{w}.origins.{name}: '{origin}' is not one of {', '.join(ORIGINS)}"
                )
        page = strict.text(f["page"], f"{w}.page")
        if not page.startswith("https://"):
            raise strict.FileError(f"{w}.page: must start with https://")
        more = {
            k: strict.text(f[k], f"{w}.{k}").strip()
            for k in ("hangar", "note")
            if k in f
        }
        entries.append(
            Entry(
                strict.text(f["file"], f"{w}.file"),
                strict.text(f["use"], f"{w}.use"),
                page,
                dict(origins),
                **more,
            )
        )
    files = [entry.file for entry in entries]
    if len(set(files)) < len(files):
        raise strict.FileError("library: a drone is there twice")
    return tuple(entries)


@cache
def library() -> tuple[Entry, ...]:
    """The one that comes with Jineta."""
    text = (HERE / "library.yaml").read_text(encoding="utf-8")
    return read_library(yaml.safe_load(text))


def flights(path: Path = HERE / "library_flights.json") -> dict[str, Any]:
    """How each drone flew when it was measured, by its key."""
    return json.loads(path.read_text(encoding="utf-8"))["drones"]


def size(drone: Drone) -> float:
    """Between the two rotors that are farthest apart, centre to centre [m]."""
    hubs = np.array([rotor.position for rotor in drone.profile.params.rotors])
    return float(np.max(np.linalg.norm(hubs[:, None] - hubs[None], axis=-1)))


def thrust_to_weight(drone: Drone) -> float:
    params = drone.profile.params
    return len(params.rotors) * params.max_rotor_thrust / (params.mass * GRAVITY)


def _percent(share: float) -> str:
    return f"{100.0 * share:.0f} %"


def _ms(seconds: float) -> str:
    value = 1e3 * seconds
    return f"{value:.0f}" if value >= 20.0 else f"{value:.3g}"


def _lap(flown: dict[str, Any]) -> str:
    time = flown["lap_time"]
    return _percent(flown["finished"]) + ("" if time is None else f", {time:.2f} s")


def rows(entry: Entry, drone: Drone, flown: dict[str, Any]) -> list[dict[str, str]]:
    """What is compared of a drone, in order: label, value, origin and what it means."""
    params, velocity = drone.profile.params, drone.profile.gains.velocity
    up, down = params.motor_time_constant_up, params.motor_time_constant_down
    inertia = 1e3 * np.diag(params.inertia)
    ratio = thrust_to_weight(drone)
    tilt = float(np.degrees(velocity.max_tilt))
    others = flown["random"]
    of = entry.origins

    def row(label: str, value: str, origin: str, about: str) -> dict[str, str]:
        return dict(label=label, value=value, origin=origin, about=about)

    return [
        row("Weight", f"{1e3 * params.mass:.0f} g", of["mass"], "Ready to fly"),
        row(
            "Size", f"{1e3 * size(drone):.0f} mm", of["size"],
            "Between opposite motors",
        ),
        row(
            "Thrust / weight", f"{ratio:.2f}", of["thrust"],
            "All its motors at full throttle: how many times it could lift itself",
        ),
        row(
            "Hover thrust", _percent(1.0 / ratio), "calculated",
            "Of the full thrust, just to stay up",
        ),
        row(
            "Motor lag",
            f"{_ms(up)} ms" if up == down else f"{_ms(up)} / {_ms(down)} ms",
            of["lag"],
            "How long a motor takes to follow, speeding up and slowing down",
        ),
        row(
            "Inertia",
            ", ".join(f"{v:.2g}" for v in inertia) + " g m²",
            of["inertia"],
            "Roll, pitch and yaw: how hard it is to turn",
        ),
        row(
            "Largest lean", f"{tilt:.0f}°", "calculated",
            "How far the teacher leans it, which is what makes it speed up sideways",
        ),
        row(
            "First course, teacher", _lap(flown["first"]), FLOWN,
            "Of the drones drawn from its ranges, those that finish and stop, and "
            "their time",
        ),
        row(
            f"{len(others)} random courses",
            _percent(float(np.mean([lap["finished"] for lap in others]))),
            FLOWN,
            "Those that finish and stop with the teacher; on the hardest, "
            + _percent(min(lap["finished"] for lap in others)),
        ),
        row(
            "First course, trained", _lap(flown["quick"]), FLOWN,
            "The policy of a Quick training of its own",
        )
        if flown.get("quick")
        else row(
            "First course, trained", "not measured", "",
            "No Quick training of it was measured for the library",
        ),
    ]  # fmt: skip


def compared() -> list[dict[str, Any]]:
    """Every drone of the library, as plain data."""
    flown = flights()
    shown = []
    for entry in library():
        drone = load_drone(DRONES / entry.file)
        shown.append(
            dict(
                key=entry.key,
                name=drone.name,
                use=entry.use,
                page=entry.page,
                note=entry.note,
                hangar=entry.hangar,
                rows=rows(entry, drone, flown[entry.key]),
                sources=[
                    dict(section=section.replace("_", " "), text=text)
                    for section, text in drone.sources.items()
                ],
            )
        )
    return shown


def table() -> str:
    """The library as a table to print: a column a drone; the origin of each number by
    its first letter, "?" for those estimated here."""
    marks = {**{o: o[0] for o in (*ORIGINS, FLOWN)}, "model": "M", "estimated": "?"}
    drones = compared()
    lines = [["", *(d["name"] for d in drones)]]
    for i, first in enumerate(drones[0]["rows"]):
        cells = [d["rows"][i] for d in drones]
        lines.append(
            [
                first["label"],
                *(f"{c['value']} {marks.get(c['origin'], '')}".strip() for c in cells),
            ]
        )
    wide = [max(len(line[k]) for line in lines) for k in range(len(drones) + 1)]
    text = [
        "  ".join(cell.ljust(w) for cell, w in zip(line, wide, strict=True)).rstrip()
        for line in lines
    ]
    text += [
        "",
        "p published  m measured  M a simulator's model  ? estimated here  "
        "c calculated  s simulated",
        "",
        *(f"{d['name']}: {d['note']}." for d in drones if d["note"]),
    ]
    return "\n".join(text)
