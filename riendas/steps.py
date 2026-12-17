"""How the autopilot's rate loop follows a policy's commands: step responses.

A policy commands body rates; the rate loop under it turns them into motor
commands, and its speed and overshoot shape every manoeuvre. In training that
loop was Jineta's (`RatePilot`: gains chosen for the Iris in phase 6a); through
PX4 it is PX4's (its own gains, its control allocation, its desaturation when a
motor saturates). This measures it from outside, as a policy sees it: the drone
hovers, then one body rate is stepped to `rate` for `duration` and back by the
opposite step (so the drone ends level), and the rate PX4 estimates (ODOMETRY,
100 Hz) is recorded. The same script flies the stand-in (Jineta's rate loop
behind MAVLink), so the two loops are compared through the same pipe.

`step_metrics` reads a response: the delay (to 10 % of the step; measured
from the newest sample when the step was sent, so it includes up to one
sample, 10 ms, of the link), the rise time (10 % to 90 %) and the overshoot
(beyond the step, as a fraction of it).

    python -m riendas.steps            against PX4 SITL (or the stand-in)
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from jineta.jinete.profiles import IRIS
from jineta.jinete.px4 import hover_thrust
from riendas.mavlink import (
    MAIN_MODE_AUTO,
    MAIN_MODE_OFFBOARD,
    SITL_CONNECTION,
    SUB_MODE_AUTO_LAND,
    Link,
)

AXES = ("roll", "pitch", "yaw")


@dataclass(frozen=True)
class StepResponse:
    """One step of one body rate: the commanded rate [rad/s], the time it was
    sent [s] (PX4's clock), and the rate recorded (times [s], rates [rad/s])."""

    axis: int
    rate: float
    start: float
    times: np.ndarray
    rates: np.ndarray


def step_metrics(
    times: npt.ArrayLike, values: npt.ArrayLike, target: float, start: float
) -> dict[str, float]:
    """Delay to 10 % of `target`, rise time from 10 % to 90 % (both [s],
    linearly interpolated between samples; nan if never reached) and
    overshoot (the largest value beyond the target, as a fraction of it) of a
    response to a step to `target` at `start`."""
    t = np.asarray(times, dtype=float)
    v = np.asarray(values, dtype=float) / target
    after = t >= start
    t, v = t[after], v[after]

    def first(level: float) -> float:
        above = np.nonzero(v >= level)[0]
        if len(above) == 0:
            return float("nan")
        k = above[0]
        if k == 0:
            return float(t[0])
        return float(
            t[k - 1] + (level - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1])
        )

    t10, t90 = first(0.1), first(0.9)
    return {
        "delay": t10 - start,
        "rise": t90 - t10,
        "overshoot": max(float(np.max(v)) - 1.0, 0.0) if len(v) else float("nan"),
    }


def fly_steps(
    link: Link,
    rate: float = 2.0,
    duration: float = 0.2,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    hover: float | None = None,
) -> list[StepResponse]:
    """Take off, hover, step each body rate in turn (+rate then -rate, each
    `duration` [s], then 1.5 s of hover), land. Returns the three responses."""
    hover = hover_thrust(IRIS) if hover is None else hover
    samples: list[tuple[float, np.ndarray]] = []

    def hold(seconds: float, thrust: float, rates=(0.0, 0.0, 0.0)) -> float:
        """Stream one setpoint every 10 ms for `seconds`; returns the PX4
        time of the newest sample when it started."""
        begun = samples[-1][0] if samples else 0.0
        end = clock() + seconds
        while clock() < end:
            samples.extend(link.poll())
            link.setpoint(thrust, np.asarray(rates, dtype=float))
            sleep(0.01)
        return begun

    while link.target is None:
        link.poll()
        sleep(0.05)
    link.request_odometry(100.0)
    hold(1.0, 0.0)
    link.set_mode(MAIN_MODE_OFFBOARD)
    hold(0.5, 0.0)
    link.arm()
    hold(2.0, 0.0)  # PX4's spool-up
    hold(1.0, hover + 0.1)  # climb
    hold(1.5, hover)
    responses = []
    for axis in range(3):
        command = np.zeros(3)
        command[axis] = rate
        start = hold(duration, hover, command)
        hold(duration, hover, -command)
        hold(1.5, hover)
        times = np.array([t for t, _ in samples])
        rates = np.array([s[10 + axis] for _, s in samples])
        keep = (times >= start) & (times <= start + duration)
        responses.append(StepResponse(axis, rate, start, times[keep], rates[keep]))
    link.set_mode(MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND)
    hold(0.5, hover)
    return responses


def main() -> None:
    parser = argparse.ArgumentParser(description="Body-rate steps through PX4")
    parser.add_argument("--connection", default=SITL_CONNECTION)
    parser.add_argument("--rate", type=float, default=2.0)
    parser.add_argument("--duration", type=float, default=0.2)
    args = parser.parse_args()
    link = Link(args.connection)
    try:
        responses = fly_steps(link, args.rate, args.duration)
    finally:
        link.close()
    for response in responses:
        m = step_metrics(response.times, response.rates, response.rate, response.start)
        print(
            f"  {AXES[response.axis]:5s} step {response.rate:.1f} rad/s: delay "
            f"{1000 * m['delay']:.0f} ms, rise {1000 * m['rise']:.0f} ms, "
            f"overshoot {100 * m['overshoot']:.0f} %"
        )


if __name__ == "__main__":
    main()
