"""PX4's rate loop for many drones at once: `jinete.px4` on stacks.

The same cycle as the reference (`PX4RateController`): the gyro filters, the
PID with its integral and the yaw torque's filter, the sequential
desaturation, one row per drone, each with its own memory (filters, integral,
saturation flags). The parameters are PX4's for the profile, shared by every
drone, except one factor per drone on MC_*RATE_K (`k_factor`): with it each
drone of a training can have a faster or slower loop (phase 14b), as PX4 is
tuned on each real drone. Drone i flies as the reference with
`px4.scaled(k_factor[i])`.

The desaturation loops over the rotors (four for the Iris) with every
operation on all the drones, so each drone's numbers are the reference's.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from jineta.core.environment import GRAVITY
from jineta.escuadron.multirotor import BatchMultirotor
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.px4 import (
    INTEGRAL_ERROR_SCALE,
    MAX_LOOP_DT,
    MIN_LOOP_DT,
    MINIMUM_YAW_MARGIN,
    PITCH,
    ROLL,
    THRUST_X,
    THRUST_Y,
    THRUST_Z,
    WEAK_EFFECTIVENESS,
    YAW,
    Allocation,
    PX4RateParams,
    alpha,
    butterworth,
    dgyro_alpha,
    motor_signal,
    thrust_scale,
)

# Which drones: None for all, a boolean mask (n,) or an array of indices.
Drones = npt.ArrayLike | None


def _rows(drones: Drones) -> slice | np.ndarray:
    return slice(None) if drones is None else np.asarray(drones)


def _desaturation_gains(
    vector: np.ndarray, setpoints: np.ndarray, low: float, high: float
) -> np.ndarray:
    """`jinete.px4._desaturation_gain` for every drone: setpoints (n,
    rotors), the vector (rotors,); gains (n,)."""
    n = len(setpoints)
    k_min, k_max = np.zeros(n), np.zeros(n)
    for i in range(setpoints.shape[1]):
        if abs(vector[i]) < WEAK_EFFECTIVENESS:
            continue
        below = setpoints[:, i] < low
        k = (low - setpoints[:, i]) / vector[i]
        k_min = np.where(below, np.minimum(k_min, k), k_min)
        k_max = np.where(below, np.maximum(k_max, k), k_max)
        above = setpoints[:, i] > high
        k = (high - setpoints[:, i]) / vector[i]
        k_min = np.where(above, np.minimum(k_min, k), k_min)
        k_max = np.where(above, np.maximum(k_max, k), k_max)
    return k_min + k_max


def _desaturate(
    setpoints: np.ndarray,
    vector: np.ndarray,
    low: float,
    high: float,
    increase_only: bool = False,
) -> np.ndarray:
    """`jinete.px4._desaturate` for every drone: with `increase_only`, a drone
    whose first gain is negative is left as it was."""
    gains = _desaturation_gains(vector, setpoints, low, high)
    if increase_only:
        left = gains < 0.0
        gains = np.where(left, 0.0, gains)
    moved = setpoints + gains[:, None] * vector
    second = 0.5 * _desaturation_gains(vector, moved, low, high)
    result = moved + second[:, None] * vector
    if increase_only:
        result = np.where(left[:, None], setpoints, result)
    return result


def allocate(mix: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """`jinete.px4.allocate` for every drone: controls (n, 6) -> the rotors'
    outputs (n, rotors) before clipping."""
    setpoints = (
        controls[:, ROLL : ROLL + 1] * mix[:, ROLL]
        + controls[:, PITCH : PITCH + 1] * mix[:, PITCH]
        + controls[:, THRUST_X : THRUST_X + 1] * mix[:, THRUST_X]
        + controls[:, THRUST_Y : THRUST_Y + 1] * mix[:, THRUST_Y]
        + controls[:, THRUST_Z : THRUST_Z + 1] * mix[:, THRUST_Z]
    )
    low, high = 0.0, 1.0
    setpoints = _desaturate(setpoints, mix[:, THRUST_Z], low, high, increase_only=True)
    setpoints = _desaturate(setpoints, mix[:, ROLL], low, high)
    setpoints = _desaturate(setpoints, mix[:, PITCH], low, high)
    setpoints = setpoints + controls[:, YAW : YAW + 1] * mix[:, YAW]
    yaw_high = high + (high - low) * MINIMUM_YAW_MARGIN
    setpoints = _desaturate(setpoints, mix[:, YAW], low, yaw_high)
    return _desaturate(setpoints, mix[:, THRUST_Z], low, high, increase_only=True)


@dataclass
class BatchPX4RateController:
    """PX4's rate loop for n drones: rate setpoints (n, 3) and normalised
    thrusts (n,) -> relative thrusts (n, rotors), as `PX4RateController`."""

    params: MultirotorParams
    px4: PX4RateParams
    dt: float
    n: int
    k_factor: np.ndarray = field(init=False)  # (n,) on every MC_*RATE_K
    allocation: Allocation = field(init=False, repr=False)
    lowpass: np.ndarray = field(init=False, repr=False)
    dgyro: float = field(init=False, repr=False)
    yaw_alpha: float = field(init=False, repr=False)
    delay: np.ndarray = field(init=False)  # (2, n, 3)
    rate: np.ndarray = field(init=False)  # (n, 3)
    acceleration: np.ndarray = field(init=False)  # (n, 3)
    integral: np.ndarray = field(init=False)  # (n, 3)
    yaw_torque: np.ndarray = field(init=False)  # (n,)
    saturated_up: np.ndarray = field(init=False)  # (n, 3)
    saturated_down: np.ndarray = field(init=False)  # (n, 3)

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        if self.n < 1:
            raise ValueError("n (number of drones) must be >= 1")
        self.allocation = Allocation.of(self.params)
        rate = 1.0 / self.dt
        self.lowpass = butterworth(rate, self.px4.gyro_cutoff)
        self.dgyro = dgyro_alpha(rate, self.px4.dgyro_cutoff)
        self.yaw_alpha = alpha(
            np.clip(self.dt, MIN_LOOP_DT, MAX_LOOP_DT), self.px4.yaw_torque_cutoff
        )
        self.k_factor = np.ones(self.n)
        self.delay = np.zeros((2, self.n, 3))
        self.rate = np.zeros((self.n, 3))
        self.acceleration = np.zeros((self.n, 3))
        self.integral = np.zeros((self.n, 3))
        self.yaw_torque = np.zeros(self.n)
        self.saturated_up = np.zeros((self.n, 3), dtype=bool)
        self.saturated_down = np.zeros((self.n, 3), dtype=bool)

    def reset(self, drones: Drones = None) -> None:
        """Start these drones' loops again (all by default), at rest: the
        reference's `reset()` for each."""
        rows = _rows(drones)
        self.delay[:, rows] = 0.0
        self.rate[rows] = 0.0
        self.acceleration[rows] = 0.0
        self.integral[rows] = 0.0
        self.yaw_torque[rows] = 0.0
        self.saturated_up[rows] = False
        self.saturated_down[rows] = False

    def update(
        self,
        rate_setpoints: np.ndarray,
        thrusts: np.ndarray,
        gyros: np.ndarray,
        landed: np.ndarray,
    ) -> np.ndarray:
        """One cycle for every drone: the rotors' relative thrusts (n, rotors)
        in [0, 1] for rate setpoints (n, 3) [rad/s], normalised thrusts (n,),
        gyro samples (n, 3) [rad/s] and which drones are landed (n,)."""
        px4 = self.px4
        b0, b1, b2, a1, a2 = self.lowpass
        newest = gyros - self.delay[0] * a1 - self.delay[1] * a2
        rates = newest * b0 + self.delay[0] * b1 + self.delay[1] * b2
        self.delay = np.stack([newest, self.delay[0]])
        raw = (rates - self.rate) / self.dt
        self.acceleration = self.acceleration + self.dgyro * (raw - self.acceleration)
        self.rate = rates

        k = self.k_factor[:, None] * np.array(px4.k)
        error = rate_setpoints - rates
        torque = (
            k * np.array(px4.p) * error
            + self.integral
            - k * np.array(px4.d) * self.acceleration
            + px4.feedforward * rate_setpoints
        )
        e = np.where(self.saturated_up, np.minimum(error, 0.0), error)
        e = np.where(self.saturated_down, np.maximum(e, 0.0), e)
        factor = np.maximum(0.0, 1.0 - (e / INTEGRAL_ERROR_SCALE) ** 2)
        dt = np.clip(self.dt, MIN_LOOP_DT, MAX_LOOP_DT)
        grown = np.clip(
            self.integral + factor * (k * np.array(px4.i)) * e * dt,
            -px4.limit,
            px4.limit,
        )
        self.integral = np.where(np.asarray(landed)[:, None], self.integral, grown)
        self.yaw_torque = self.yaw_torque + self.yaw_alpha * (
            torque[:, 2] - self.yaw_torque
        )
        torque[:, 2] = self.yaw_torque

        controls = np.zeros((self.n, 6))
        controls[:, :3] = torque
        controls[:, THRUST_Z] = -thrusts
        outputs = np.clip(allocate(self.allocation.mix, controls), 0.0, 1.0)
        allocated = (outputs @ self.allocation.effectiveness.T) * self.allocation.scale
        unallocated = torque - allocated[:, :3]
        achieved = np.sum(unallocated**2, axis=1, keepdims=True) < 1e-6
        epsilon = float(np.finfo(np.float32).eps)
        self.saturated_up = (unallocated > epsilon) & ~achieved
        self.saturated_down = (unallocated < -epsilon) & ~achieved
        return outputs


@dataclass
class BatchPX4RatePilot:
    """`jinete.px4.PX4RatePilot` for n drones, as `BatchRatePilot` is
    `RatePilot`'s: `thrust_command` (n,) [N], `rate_command` (n, 3) [rad/s],
    `landed` (n,). Each rotor is sent signal times its drone's maximum speed
    (the drone's own, which the battery sets; PX4 knows only the profile).

    `gyro_noise` [rad/s]: the standard deviation of white noise on each
    drone's gyro, drawn from `rng` (0: the true rates)."""

    vehicle: BatchMultirotor
    px4: PX4RateParams
    dt: float
    landed: npt.ArrayLike = False
    gyro_noise: float = 0.0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    thrust_command: np.ndarray = field(init=False)
    rate_command: np.ndarray = field(init=False)
    rate_loop: BatchPX4RateController = field(init=False, repr=False)
    scale: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        n = self.vehicle.n
        self.landed = np.broadcast_to(np.asarray(self.landed, bool), (n,)).copy()
        self.thrust_command = np.zeros(n)
        self.rate_command = np.zeros((n, 3))
        self.rate_loop = BatchPX4RateController(
            self.vehicle.params, self.px4, self.dt, n
        )
        self.scale = thrust_scale(self.vehicle.params)

    def reset(self, drones: Drones = None) -> None:
        """Start these drones' loops again (all by default). Whether they are
        landed is left as it is."""
        self.rate_loop.reset(drones)

    def __call__(self, t: float | np.ndarray, states: np.ndarray) -> None:
        """The pre_step hook: update the rotor speed commands of the vehicles."""
        weight = self.vehicle.params.mass * GRAVITY
        self.landed = self.landed & ~(self.thrust_command > weight)
        gyros = states[:, 10:13]
        if self.gyro_noise > 0.0:
            gyros = gyros + self.rng.normal(0.0, self.gyro_noise, gyros.shape)
        relative = self.rate_loop.update(
            self.rate_command, self.thrust_command / self.scale, gyros, self.landed
        )
        signal = motor_signal(relative, self.px4.thrust_model_factor)
        self.vehicle.rotor_speed_command = signal * self.vehicle.max_rotor_speed
