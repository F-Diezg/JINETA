"""What an agent was trained in, kept with it: its world (phase 15).

A policy flies well only in what it was trained in: the course (or the kind of
course), the drone, the effects of a real flight (`Realism`: the lab, the
ranges its drones were drawn from, the rate loop under it) and the rule at the
finish. Before phase 15 an agent kept the course's name and the realism as a
label (`realism_label`), which `realism_from_label` read back by guessing among
the presets: a drone of someone's own, its ranges or its PX4 parameters could
not be told apart from the Iris. A `World` holds all of it, and an agent keeps
it whole in its info (`world_info`, as JSON text: an agent's info holds numbers
and text), so whatever flies the agent again (the examples, `riendas`, the
stand-in) flies it in its own world (`world_of`). An agent from before keeps
being read by its label, on the Iris and on a course given to it.

`realism_for(drone, realism)` is a realism for a drone: the realism's effects,
with the drone's own ranges where it draws drones and the drone's own PX4
parameters where it flies PX4's rate loop.
"""

import json
from dataclasses import dataclass, field, fields, replace
from typing import Any

from jineta.atalaya.estimator import Sensors
from jineta.campo.course import Course, course_from_dict, course_to_dict
from jineta.jinete.px4 import PX4RateParams
from jineta.picadero.drone import IRIS_DRONE, Drone, drone_from_dict, drone_to_dict
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.randomization import NARROWED, Randomization
from jineta.picadero.realism import IDEAL, Realism

# The key of an agent's info that holds its world.
WORLD_KEY = "world"


@dataclass(frozen=True, eq=False)
class World:
    """What an agent flies in (see the module): the course (None for random
    courses: the agent was trained on many), the drone, the realism, the rule
    at the finish and the surfaces it sees around it."""

    course: Course | None
    drone: Drone = IRIS_DRONE
    realism: Realism = field(default_factory=Realism)
    stop: StopAfterFinish | None = None
    nearest: int = 0

    def env_kwargs(self) -> dict[str, Any]:
        """The keywords of a `CourseEnv` in this world (but its course)."""
        return {
            "profile": self.drone.profile,
            "realism": self.realism,
            "stop": self.stop,
            "nearest": self.nearest,
        }

    def nominal(self) -> "World":
        """The same world with the drone's own numbers: nothing drawn (its
        nominal latency kept; a hover thrust the policy sees, exact)."""
        exact = None if self.realism.hover_thrust_error is None else 0.0
        realism = replace(self.realism, randomization=None, hover_thrust_error=exact)
        return replace(self, realism=realism)


def realism_for(drone: Drone, realism: Realism) -> Realism:
    """A realism for a drone: the drone's ranges where it draws drones, and
    the drone's PX4 parameters where it flies PX4's rate loop."""
    if realism.randomization is not None:
        realism = replace(realism, randomization=drone.ranges)
    if realism.autopilot is not None:
        realism = replace(realism, autopilot=drone.px4)
    return realism


# ---- to and from plain data ------------------------------------------------------


def _numbers(item: Any) -> dict[str, Any]:
    return {f.name: getattr(item, f.name) for f in fields(item)}


def realism_to_dict(realism: Realism) -> dict[str, Any]:
    """A realism as plain data (`realism_from_dict` builds it back)."""
    ranges = realism.randomization
    return {
        "motor_lag": realism.motor_lag,
        "ground_effect": realism.ground_effect,
        "sensors": None if realism.sensors is None else _numbers(realism.sensors),
        "latency": realism.latency,
        "randomization": None
        if ranges is None
        else {name: list(value) for name, value in _numbers(ranges).items()},
        "autopilot": None if realism.autopilot is None else realism.autopilot.to_px4(),
        "hover_thrust_error": realism.hover_thrust_error,
    }


def realism_from_dict(data: dict[str, Any]) -> Realism:
    """The realism of `realism_to_dict`. One from before phase 20 says nothing
    of the hover thrust: its policy does not see it."""
    ranges = data["randomization"]
    error = data.get("hover_thrust_error")
    return Realism(
        motor_lag=bool(data["motor_lag"]),
        ground_effect=bool(data["ground_effect"]),
        sensors=None if data["sensors"] is None else Sensors(**data["sensors"]),
        latency=float(data["latency"]),
        randomization=None
        if ranges is None
        else Randomization(**{k: tuple(v) for k, v in ranges.items()}),
        autopilot=None
        if data["autopilot"] is None
        else PX4RateParams.from_px4(data["autopilot"]),
        hover_thrust_error=None if error is None else float(error),
    )


def world_to_dict(world: World) -> dict[str, Any]:
    """A world as plain data (JSON can write it; `world_from_dict`)."""
    return {
        "course": None if world.course is None else course_to_dict(world.course),
        "drone": drone_to_dict(world.drone),
        "realism": realism_to_dict(world.realism),
        "stop": None if world.stop is None else _numbers(world.stop),
        "nearest": world.nearest,
    }


def world_from_dict(data: dict[str, Any]) -> World:
    """The world of `world_to_dict`. Its course is rebuilt as it was flown,
    without the checks a course file gets now (`campo.course.check_ways`)."""
    course = data["course"]
    return World(
        course=None if course is None else course_from_dict(course, ways=False),
        drone=drone_from_dict(data["drone"]),
        realism=realism_from_dict(data["realism"]),
        stop=None if data["stop"] is None else StopAfterFinish(**data["stop"]),
        nearest=int(data["nearest"]),
    )


def world_info(world: World) -> dict[str, str]:
    """The entry of an agent's info that keeps its world."""
    return {WORLD_KEY: json.dumps(world_to_dict(world))}


def world_of(agent: Any, course: Course | None = None) -> World:
    """The world an agent was trained in, from its info, on `course` if one is
    given (another course for the same drone and realism). An agent from
    before phase 15 keeps no world: the Iris, the realism of its label, its
    stop and surroundings, on `course` (which it then needs)."""
    info = agent.info
    if WORLD_KEY in info:
        world = world_from_dict(json.loads(str(info[WORLD_KEY])))
        return world if course is None else replace(world, course=course)
    if course is None:
        raise ValueError(
            "this agent is from before phase 15 and keeps no course: give one"
        )
    return World(
        course,
        IRIS_DRONE,
        realism_from_label(str(info.get("realism", ""))),
        StopAfterFinish() if info.get("stop") else None,
        int(info.get("nearest", 0)),
    )


# ---- labels (the agents of phases 11 to 14b) ----------------------------------------


def realism_label(realism: Realism, stop: StopAfterFinish | None = None) -> str:
    """The effects of a realism (and the stop rule) in a few words, for an
    agent's info: "ideal" when there are none."""
    parts = [
        name
        for name, on in (
            ("motor lag", realism.motor_lag),
            ("ground effect", realism.ground_effect),
            ("sensors", realism.sensors is not None),
            (f"latency {1000 * realism.latency:.0f} ms", realism.latency > 0.0),
            (_randomised(realism), realism.randomization is not None),
            ("PX4 rate loop", realism.autopilot is not None),
            ("hover thrust seen", realism.hover_thrust_error is not None),
            ("stop", stop is not None),
        )
        if on
    ]
    return ", ".join(parts) if parts else "ideal"


def _randomised(realism: Realism) -> str:
    """How a realism draws its drones, for its label."""
    if realism.randomization is None or realism.randomization == Randomization():
        return "randomised"
    if realism.randomization == NARROWED:
        return "randomised (narrowed)"
    return "randomised (custom ranges)"


def realism_from_label(label: str) -> Realism:
    """The realism an agent was trained in, from its info's label
    (`realism_label`): the randomised lab, the lab (sensors without draws) or
    the ideal simulator, through PX4's rate loop if the label says so."""
    from jineta.picadero.realism import (
        LAB,
        PX4_LAB,
        RANDOMISED_LAB,
        RANDOMISED_PX4_LAB,
    )

    px4 = "PX4 rate loop" in label
    if "randomised" in label:
        lab = RANDOMISED_PX4_LAB if px4 else RANDOMISED_LAB
        ranges = NARROWED if "narrowed" in label else Randomization()
        if lab.randomization == ranges:
            return lab  # the preset itself
        return replace(lab, randomization=ranges)
    if "sensors" in label:
        return PX4_LAB if px4 else LAB
    return replace(IDEAL, autopilot=PX4RateParams()) if px4 else IDEAL
