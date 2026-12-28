"""PX4's rate-loop gains for a drone that nobody has tuned.

A real drone's gains are found by flying it. This gives a drone made of parts the
ones a careful tuner would stop at: the fastest loop that still keeps a distance
from oscillating, reckoned from what the loop is made of.

Round the loop (one axis, small motions, hovering):

    error -> P + I/s + D s -> normalised torque -> motor lag -> K/s -> rate
                       <- gyro filter <- sampling, one step ---------'

K is the angular acceleration of a normalised torque of 1 (`authority`): large on a
small drone, whose arms are short but whose inertia is far smaller. The same P on
two drones is therefore two different loops: what matters is P K, near the
frequency where the loop's gain crosses 1.

Two distances from oscillating:
  - gain margin: how many times larger the gains could be;
  - phase margin: how many degrees more delay it could take where the gain is 1.

`design` takes the largest P with a gain margin of at least `GAIN_MARGIN` and a
phase margin of at least `PHASE_MARGIN`, in the simulator's own steps (100 Hz),
which are slower than PX4's and so the stricter ones. I and D follow P in
proportions chosen here to match PX4's airframes that people fly (4019_x500_v2,
4052_holybro_qav250): I = P w / 12, with w = P K, and D = 0.6 tau P, tau the motors'
lag. The gyro's filters are those airframes' too, by size.

`jinete.px4` is the loop itself; this module only looks at its linear part.
"""

from dataclasses import dataclass

import numpy as np

from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.px4 import PX4RateParams, alpha, butterworth, dgyro_alpha, mix

STEP = 0.01  # [s] of the simulator's rate loop
GAIN_MARGIN = 3.0
PHASE_MARGIN = 50.0  # [deg]
INTEGRAL, DERIVATIVE = 1.0 / 12.0, 0.6
YAW_INTEGRAL = 0.5  # of P: PX4's defaults, 0.1 and 0.2
# PX4's own limits (mc_rate_control_params.yaml, main at ff4e7f1).
LEAST_P, MOST_P, MOST_D = 0.01, 0.5, 0.01
MOST_YAW_P = 0.2  # PX4's default: a big drone's yaw has room for more, unused

# IMU_GYRO_CUTOFF and IMU_DGYRO_CUTOFF [Hz], up to a propeller's diameter [m]: a
# larger propeller shakes the frame at lower frequencies.
FILTERS = (
    (0.153, 90.0, 50.0),  # 4050_generic_250
    (0.229, 40.0, 20.0),  # PX4's defaults
    (np.inf, 30.0, 20.0),  # 4019_x500_v2
)


@dataclass(frozen=True)
class Margins:
    """Where the loop's gain crosses 1 [rad/s], its phase margin [deg] and its
    gain margin."""

    crossover: float
    phase: float
    gain: float


def authority(params: MultirotorParams) -> np.ndarray:
    """The angular acceleration (3,) [rad/s^2] of a normalised torque of 1 about
    each axis, through PX4's mix."""
    thrusts = mix(params)[:, :3] * params.max_rotor_thrust  # [N] per unit of torque
    y = np.array([rotor.position[1] for rotor in params.rotors])
    x = np.array([rotor.position[0] for rotor in params.rotors])
    spin = np.array([rotor.spin for rotor in params.rotors])
    torque = np.array([-y, x, spin * params.moment_constant])
    return np.einsum("ai,ia->a", torque, thrusts) / np.diag(params.inertia)


def _open_loop(px4: PX4RateParams, axis: int, k: float, tau: float, step: float, w):
    """The gain round the loop at the frequencies w [rad/s], one step at a time as
    `PX4RateController` runs it, with the motors' lag held over each step."""
    back = np.exp(-1j * w * step)  # one step earlier
    b0, b1, b2, a1, a2 = butterworth(1.0 / step, px4.gyro_cutoff)
    gyro = (b0 + b1 * back + b2 * back**2) / (1.0 + a1 * back + a2 * back**2)
    share = dgyro_alpha(1.0 / step, px4.dgyro_cutoff)
    slope = share / (1.0 - (1.0 - share) * back) * (1.0 - back) / step
    summed = step * back / (1.0 - back)
    control = px4.kp[axis] + px4.ki[axis] * summed + px4.kd[axis] * slope
    if axis == 2:
        share = alpha(step, px4.yaw_torque_cutoff)
        control = control * share / (1.0 - (1.0 - share) * back)
    left = np.exp(-step / tau) if tau > 0.0 else 0.0
    turn = k * (summed - tau * (1.0 - left) * back / (1.0 - left * back))
    return control * gyro * turn


def margins(
    params: MultirotorParams, px4: PX4RateParams, axis: int = 0, step: float = STEP
) -> Margins:
    """How far one axis (0 roll, 1 pitch, 2 yaw) is from oscillating."""
    k = float(authority(params)[axis])
    return _margins(px4, axis, k, _lag(params), step)


def _lag(params: MultirotorParams) -> float:
    return (params.motor_time_constant_up + params.motor_time_constant_down) / 2.0


def _margins(px4, axis, k, tau, step) -> Margins:
    w = np.geomspace(0.2, np.pi / step * 0.9999, 2500)
    loop = _open_loop(px4, axis, k, tau, step, w)
    size = np.abs(loop)
    crossings = np.flatnonzero((size[:-1] >= 1.0) & (size[1:] < 1.0))
    if len(crossings) == 0:
        return Margins(0.0, 180.0, np.inf)
    turns = np.unwrap(np.angle(loop))
    turns -= 2.0 * np.pi * np.ceil(turns[0] / (2.0 * np.pi))  # it starts lagging
    phase = min(180.0 + np.degrees(turns[crossings]))
    turned = np.flatnonzero(np.diff(np.sign(loop.imag)))
    against = [i for i in turned if loop.real[i] < 0.0 and w[i] > w[crossings[0]] / 2]
    gain = min((1.0 / size[i] for i in against), default=np.inf)
    return Margins(float(w[crossings[-1]]), float(phase), float(gain))


def _gains(p: float, axis: int, k: float, tau: float) -> tuple[float, float, float]:
    if axis == 2:
        return p, YAW_INTEGRAL * p, 0.0
    return p, INTEGRAL * p * p * k, min(DERIVATIVE * tau * p, MOST_D)


def design(params: MultirotorParams, step: float = STEP) -> PX4RateParams:
    """The rate loop for a drone (see the module)."""
    tau, k = _lag(params), authority(params)
    diameter = 2.0 * params.propeller_radius
    gyro, dgyro = next((g, d) for most, g, d in FILTERS if diameter <= most)
    chosen = []
    for axis in range(3):
        best = _gains(LEAST_P, axis, k[axis], tau)
        for p in np.geomspace(LEAST_P, MOST_YAW_P if axis == 2 else MOST_P, 90):
            gains = _gains(float(p), axis, float(k[axis]), tau)
            loop = PX4RateParams(
                *((g,) * 3 for g in gains), gyro_cutoff=gyro, dgyro_cutoff=dgyro
            )
            m = _margins(loop, axis, float(k[axis]), tau, step)
            if m.gain >= GAIN_MARGIN and m.phase >= PHASE_MARGIN:
                best = gains
            elif best[0] > LEAST_P:
                break  # past the largest P that keeps them
        chosen.append(best)
    p, i, d = zip(*chosen, strict=True)
    return PX4RateParams(
        p=tuple(round(v, 3) for v in p),
        i=tuple(round(v, 3) for v in i),
        d=tuple(round(v, 4) for v in d),
        gyro_cutoff=gyro,
        dgyro_cutoff=dgyro,
    )


# The loops above the rate loop. A drone from the hangar has three to ten times its
# weight in thrust, so the thrust does not hold it back as it does the Iris and the
# X500 (T/W 1.9 and 1.7): what does is how fast it can tilt, with motors three to
# seven times slower than those two are modelled with. Its attitude gain is a little
# above the Iris's 5 1/s, it turns at 2.5 rad/s at most (the Iris, 3.5), and it leans
# less the slower its rate loop is (`max_tilt`; the Iris, 45 degrees).
#
# Chosen by flying the automatic teacher with the five builds of the catalogue, 96
# drawn drones each, on the first course and six random ones (seed 7), then checked
# on six more (seed 99). With the Iris's numbers they finish 100, 98, 77, 36 and 44 %
# of the first course (5 to 15 inches; 64 drones each); with these, 99, 100, 94, 93
# and 89 % of the thirteen courses on average, the X500's own file 93 %.
ATTITUDE_GAIN = 6.0  # [1/s], roll and pitch
RATE_LIMIT = 2.5  # [rad/s], roll and pitch
LEAST_TILT, MOST_TILT = 25.0, 37.0  # [deg]
LEAST_THRUST = 0.3  # of the weight: the bottom of the thrust range where the
#   Iris's, 0.1 of the thrust, is more (at T/W 10 it could not come down with that)


def max_tilt(crossover: float) -> float:
    """How far a drone may lean [deg], with a rate loop that crosses there
    [rad/s]: a degree more for each rad/s."""
    return float(np.clip(np.round(crossover + 3.0), LEAST_TILT, MOST_TILT))


def thrust_floor(thrust_to_weight: float) -> float:
    """The bottom of the velocity loop's thrust range, a share of full thrust."""
    return min(0.1, LEAST_THRUST / thrust_to_weight)
