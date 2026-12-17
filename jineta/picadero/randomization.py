"""Domain randomisation: every episode a slightly different drone.

The numbers of a simulated drone are only approximately those of the real one:
its mass with or without a camera, an inertia estimated from a drawing, the
thrust of propellers that wear and of a battery that runs down, drag coefficients
that nobody measured. A policy trained on one exact drone can learn to rely on
numbers that are wrong (phase 11's policy flew on a knife's edge). Domain
randomisation draws the numbers anew at the start of every episode, inside
ranges that cover what the real drone could be, so the policy learns to fly all
of them, and with luck the real one among them (Tobin et al. 2017 named it, for
images; for the dynamics of robots it is the usual way from a simulator to a
real vehicle).

`Randomization` gives the ranges: factors on the profile's numbers, drawn
uniformly (or uniformly in their logarithm, for the ranges that span a factor of
two either way, so that half and double are as likely), and the latency in
seconds. The controller (the rate loop) keeps the profile's numbers: it does not
know which drone it flies, as PX4 does not.

The ranges are chosen here, not measured (the real drone is measured in phase
14); each says why:
  - mass x [0.9, 1.1]: a payload or another battery;
  - inertia x [0.8, 1.2], one factor for the whole tensor (scaling each axis on
    its own breaks the triangle inequality of a flat drone like the Iris, whose
    I_zz is almost I_xx + I_yy);
  - thrust coefficient x [0.9, 1.1]: propellers, their wear, the air;
  - maximum rotor speed x [0.85, 1.0]: the battery running down (a LiPo cell
    from 4.2 V full to ~3.7 V, -12 %), which is how the battery is covered in
    this phase;
  - moment constant x [0.8, 1.2];
  - rotor drag and body drag x [0.5, 2] (log): the profile's weakest numbers
    (the body drag is a generic PX4 default);
  - motor time constants x [0.5, 2] (log), one factor for both: the Iris's are
    the simulator's, not a measurement;
  - latency [0, 40] ms: 20 ms is the chosen nominal (`realism.LAB`);
  - rate loop x [0.8, 1.25] (log), a factor on every K of PX4's rate loop
    (phase 14b; drawn only when the environment flies PX4's loop,
    `draw_rate_loop`): a real drone's PX4 is tuned to it, so its loop is not
    exactly the defaults'.
"""

from dataclasses import dataclass

import numpy as np

from jineta.jinete.multirotor import MultirotorParams

Range = tuple[float, float]


@dataclass(frozen=True)
class Randomization:
    """The ranges drawn at the start of every episode (see the module):
    factors on the profile's numbers, and the latency [s]."""

    mass: Range = (0.9, 1.1)
    inertia: Range = (0.8, 1.2)
    thrust_coefficient: Range = (0.9, 1.1)
    max_rotor_speed: Range = (0.85, 1.0)
    moment_constant: Range = (0.8, 1.2)
    rotor_drag: Range = (0.5, 2.0)
    body_drag: Range = (0.5, 2.0)
    motor_time_constant: Range = (0.5, 2.0)
    latency: Range = (0.0, 0.04)
    rate_loop: Range = (0.8, 1.25)

    # Ranges drawn uniformly in their logarithm.
    LOG = ("rotor_drag", "body_drag", "motor_time_constant", "rate_loop")

    def __post_init__(self) -> None:
        for name in (
            "mass",
            "inertia",
            "thrust_coefficient",
            "max_rotor_speed",
            "moment_constant",
            "rotor_drag",
            "body_drag",
            "motor_time_constant",
            "rate_loop",
        ):
            low, high = getattr(self, name)
            if not 0.0 < low <= high:
                raise ValueError(f"{name} must be a range 0 < low <= high")
        low, high = self.latency
        if not 0.0 <= low <= high:
            raise ValueError("latency must be a range 0 <= low <= high")

    def _draw(self, name: str, rng: np.random.Generator, k: int) -> np.ndarray:
        low, high = getattr(self, name)
        if name in self.LOG:
            return np.exp(rng.uniform(np.log(low), np.log(high), k))
        return rng.uniform(low, high, k)

    def draw(
        self, params: MultirotorParams, rng: np.random.Generator, k: int
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """The numbers of k new drones around the profile `params` (keywords of
        `BatchMultirotor.set_parameters`) and their latencies (k,) [s]."""
        tau = self._draw("motor_time_constant", rng, k)
        values = {
            "mass": params.mass * self._draw("mass", rng, k),
            "inertia": params.inertia * self._draw("inertia", rng, k)[:, None, None],
            "thrust_coefficient": params.thrust_coefficient
            * self._draw("thrust_coefficient", rng, k),
            "max_rotor_speed": params.max_rotor_speed
            * self._draw("max_rotor_speed", rng, k),
            "moment_constant": params.moment_constant
            * self._draw("moment_constant", rng, k),
            "rotor_drag_coefficient": params.rotor_drag_coefficient
            * self._draw("rotor_drag", rng, k),
            "body_drag_area": params.body_drag_area
            * self._draw("body_drag", rng, k)[:, None],
            "motor_time_constant_up": params.motor_time_constant_up * tau,
            "motor_time_constant_down": params.motor_time_constant_down * tau,
        }
        return values, rng.uniform(*self.latency, k)

    def draw_rate_loop(self, rng: np.random.Generator, k: int) -> np.ndarray:
        """The factors on PX4's K of k new drones' rate loops (k,). Drawn after
        `draw`, and only for PX4's loop, so the draws of an environment over
        Jineta's loop are those of phase 12."""
        return self._draw("rate_loop", rng, k)

    @property
    def max_latency(self) -> float:
        return self.latency[1]


# No randomisation at all: every range a single point (the profile's numbers,
# no latency); a check that randomising changes nothing by itself.
NONE = Randomization(
    mass=(1.0, 1.0),
    inertia=(1.0, 1.0),
    thrust_coefficient=(1.0, 1.0),
    max_rotor_speed=(1.0, 1.0),
    moment_constant=(1.0, 1.0),
    rotor_drag=(1.0, 1.0),
    body_drag=(1.0, 1.0),
    motor_time_constant=(1.0, 1.0),
    latency=(0.0, 0.0),
    rate_loop=(1.0, 1.0),
)


# Narrower ranges for the drone that will fly through PX4 (phase 14b, loose
# end 46): measured (phase 14b, examples.sensitivity) the policies fail on the
# drones whose ranges compound to a thrust-to-weight ratio below ~1.5 (phase
# 11's policy finishes 0 % of the third from 1.17 to 1.52 and 27.5 % of the
# third above 1.70) and on the longest latencies (2.6 % of the third above 27
# ms). Each range narrowed is one a real drone can be held to, so it becomes
# a rule of its flights (riendas/FIRST_FLIGHTS.md):
#   - mass x [0.95, 1.05]: weighed with its battery; a payload known;
#   - thrust coefficient x [0.95, 1.05]: measured on a thrust stand;
#   - maximum rotor speed x [0.90, 1.0]: the battery above ~3.8 V a cell
#     under load (0.9 of 4.2 V), swapped below it;
#   - latency [5, 30] ms: the chain from the estimate to the rate loop,
#     measured on the author's computer through the stand-in at median 4.5
#     ms and at most 26.7 ms (phase 14), the real chain to be measured.
# Inertia, moment constant, body drag, the motors' lag and the rate loop's K
# keep their ranges (no third of them failed much more than another). The
# rotor drag keeps its range too, although its thirds differ (phase 11's
# policy fails the least drag, the classical baseline the most): it is the
# profile's weakest number and no rule of a flight holds it; a real drone's
# is to be measured. The thrust-to-weight ratio (the profile's 1.90) can be
# drawn from 1.39 to 2.10 (from 1.12 to 2.32 with the phase 12 ranges);
# median 1.71 (1.62).
NARROWED = Randomization(
    mass=(0.95, 1.05),
    thrust_coefficient=(0.95, 1.05),
    max_rotor_speed=(0.9, 1.0),
    latency=(0.005, 0.03),
)
