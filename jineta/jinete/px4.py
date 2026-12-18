"""PX4's multirotor rate loop, as PX4 runs it: the autopilot under a policy.

A policy flown through PX4 commands body rates and a normalised thrust (what
PX4 takes from a companion computer in offboard mode); PX4's own rate loop
turns them into motor signals. Until phase 14b Jineta trained policies over
its own rate loop (`jinete.control.RateController`: an angular acceleration
per rate error, multiplied by the profile's inertia), which is faster than
PX4's (phase 14, step 7: rise 83 ms against 135 ms), and a policy trained on
it did not fly the course through PX4. This module is PX4's loop, stage by
stage, read in its source (PX4-Autopilot main at commit b5f21ea, November
2026) and checked against PX4's own flight log in SITL (tests):

1. The gyro filters (`src/modules/sensors/vehicle_angular_velocity`): each
   gyro sample goes through a second-order Butterworth low-pass filter
   (IMU_GYRO_CUTOFF, 40 Hz; `LowPassFilter2p`, bilinear transform, Direct
   Form II); the angular acceleration for the D term is the difference of two
   filtered samples over the sample interval, through a first-order low-pass
   filter (IMU_DGYRO_CUTOFF, 20 Hz; `AlphaFilter`, alpha = dt / (tau + dt)).
   A filter whose cutoff is not below half the sample rate is off, as in PX4.
2. The rate controller (`src/lib/rate_control`, `src/modules/mc_rate_control`):
   torque = P e + integral - D (angular acceleration) + FF (rate setpoint),
   e = rate setpoint - filtered rate, each gain times MC_*RATE_K. The integral
   is updated after the torque is computed, not while landed, by first-order
   steps of I e dt with e cut to zero in an axis the allocation saturated in
   that direction, scaled by 1 - (e / 400 deg/s)^2 (less integral for large
   errors), and clamped to MC_*_INT_LIM. The yaw torque then goes through a
   first-order low-pass filter (MC_YAW_TQ_CUTOFF, 2 Hz): PX4's yaw is slow.
   Not modelled: gain compression (MC_GC_EN, off by default for a multirotor)
   and the battery scale (MC_BAT_SCALE_EN, off by default).
3. The control allocation (`src/lib/control_allocation`): the effectiveness
   matrix and its normalised pseudo-inverse (the mix), then the sequential
   desaturation without airmode (MC_AIRMODE 0, the default): roll, pitch and
   thrust mixed, the thrust only lowered to unsaturate, then roll and pitch
   reduced, then yaw added and reduced (with 15 % of headroom above full
   thrust), then the thrust lowered once more; each rotor's output clipped to
   [0, 1] is its relative thrust. What the allocation could not give
   (unallocated torque) flags the saturated axes for the integral of the next
   cycle, as PX4's control_allocator_status does.
4. The motor model (`src/lib/mixer_module`, THR_MDL_FAC): a relative thrust x
   becomes the signal s with x = f s^2 + (1 - f) s. A rotor of Jineta turns at
   s times its maximum speed (thrust ~ speed^2): f = 1 makes its thrust the
   relative thrust times its maximum, as PX4 means it.

The loop runs once per sample of the gyro: here once per simulation step, so
the step is PX4's loop period (in SITL with SIH, 4 ms: IMU_INTEG_RATE 250 Hz).
The gyro is the true body rate (a noisy one can be given). Whoever flies the
drone keeps the profile's numbers, as PX4 keeps its parameters whatever the
battery or the payload do.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import numpy.typing as npt

from jineta.core.environment import GRAVITY
from jineta.jinete.multirotor import Multirotor, MultirotorParams

# --- PX4's normalised thrust and its control allocation -----------------------

# The six axes of PX4's control allocation, in its order.
ROLL, PITCH, YAW, THRUST_X, THRUST_Y, THRUST_Z = range(6)

# A rotor thrusts along the body's -z axis (up, for a level drone).
ROTOR_AXIS = np.array([0.0, 0.0, -1.0])

# PX4 sets the mix's entries smaller than this to zero.
SMALL_MIX_ENTRY = 1e-3

# Headroom above full thrust that the yaw's desaturation may use
# (ControlAllocationSequentialDesaturation::MINIMUM_YAW_MARGIN).
MINIMUM_YAW_MARGIN = 0.15

# A rotor whose entry in a desaturation vector is smaller than this is not used
# to desaturate (computeDesaturationGain).
WEAK_EFFECTIVENESS = 0.2

FLT_EPSILON = float(np.finfo(np.float32).eps)


def effectiveness(params: MultirotorParams) -> np.ndarray:
    """PX4's effectiveness matrix (6, n) for the vehicle: column i is what
    rotor i does at its full thrust (moments [N·m] about the centre of mass,
    then forces [N], body FRD axes), built as PX4 builds it
    (`ActuatorEffectivenessRotors::computeEffectivenessMatrix`) with ct = the
    rotor's maximum thrust and km = spin * moment constant (km > 0 for a
    counter-clockwise rotor)."""
    ct = params.max_rotor_thrust
    columns = []
    for rotor in params.rotors:
        km = rotor.spin * params.moment_constant
        force = ct * ROTOR_AXIS
        moment = ct * np.cross(rotor.position, ROTOR_AXIS) - ct * km * ROTOR_AXIS
        columns.append(np.concatenate([moment, force]))
    return np.array(columns).T


def allocation_scale(mix: np.ndarray, normalize_rpy: bool = True) -> np.ndarray:
    """The scales (6,) that PX4 divides the columns of a pseudo-inverse by
    (`ControlAllocationPseudoInverse::updateControlAllocationMatrixScale`):
    with `normalize_rpy` (a multirotor: PX4 sets it for one), roll and pitch
    by one common scale, the root of the sum of squares over half the entries
    above 1e-3, and yaw by its largest entry (else 1); each force column by
    the mean size of its non-zero entries (x and y fall back to z's when they
    have none)."""

    def columns_scale(column: int) -> float:
        entries = mix[:, column]
        active = np.count_nonzero(np.abs(entries) > SMALL_MIX_ENTRY)
        if active == 0:
            return 1.0
        return float(np.sqrt(np.sum(entries**2) / (active / 2.0)))

    scale = np.ones(6)
    if normalize_rpy:
        scale[ROLL] = scale[PITCH] = max(columns_scale(ROLL), columns_scale(PITCH))
        scale[YAW] = float(np.max(mix[:, YAW]))
    for axis in (THRUST_Z, THRUST_Y, THRUST_X):  # z first: the others fall back to it
        sizes = np.abs(mix[:, axis])
        active = np.count_nonzero(sizes > FLT_EPSILON)
        scale[axis] = np.sum(sizes) / active if active else scale[THRUST_Z]
    return scale


def normalized_mix(matrix: npt.ArrayLike, normalize_rpy: bool = True) -> np.ndarray:
    """PX4's mix (n, 6) for an effectiveness matrix (6, n): its pseudo-inverse
    with the columns divided by `allocation_scale` (each only if its scale is
    above float32's epsilon), entries below 1e-3 set to zero."""
    mix = np.linalg.pinv(np.asarray(matrix, dtype=float))
    scale = allocation_scale(mix, normalize_rpy)
    if scale[ROLL] > FLT_EPSILON:
        mix[:, ROLL] /= scale[ROLL]
        mix[:, PITCH] /= scale[PITCH]
    if scale[YAW] > FLT_EPSILON:
        mix[:, YAW] /= scale[YAW]
    if scale[THRUST_X] > FLT_EPSILON:
        mix[:, THRUST_X:] /= scale[THRUST_X:]
    mix[np.abs(mix) < SMALL_MIX_ENTRY] = 0.0
    return mix


def mix(params: MultirotorParams) -> np.ndarray:
    """PX4's mix (n, 6) for the vehicle."""
    return normalized_mix(effectiveness(params))


def relative_thrusts(
    params: MultirotorParams,
    thrust: float,
    torque: npt.ArrayLike = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Each rotor's relative thrust (n,) as PX4's mix gives a normalised
    thrust `thrust` and a normalised torque [roll, pitch, yaw] (before
    desaturation and clipping)."""
    setpoint = np.zeros(6)
    setpoint[:3] = np.asarray(torque, dtype=float)
    setpoint[THRUST_Z] = -thrust  # PX4's thrust points along -z
    return mix(params) @ setpoint


def thrust_scale(params: MultirotorParams) -> float:
    """The collective thrust [N] of a normalised thrust of 1 (no torque): the
    rotors' relative thrusts at 1, at their maximum thrust."""
    return float(np.sum(relative_thrusts(params, 1.0)) * params.max_rotor_thrust)


def normalized_thrust(force: npt.ArrayLike, params: MultirotorParams) -> np.ndarray:
    """The normalised thrust PX4 takes for a collective thrust `force` [N]
    (not clipped to [0, 1]: a force beyond the rotors gives more than 1)."""
    return np.asarray(force, dtype=float) / thrust_scale(params)


def thrust_newtons(thrust: npt.ArrayLike, params: MultirotorParams) -> np.ndarray:
    """The collective thrust [N] of a normalised thrust."""
    return np.asarray(thrust, dtype=float) * thrust_scale(params)


def hover_thrust(params: MultirotorParams, gravity: float = GRAVITY) -> float:
    """The normalised thrust that holds the vehicle up (at the profile's
    reference density): what PX4's hover thrust (MPC_THR_HOVER) should be."""
    return params.mass * gravity / thrust_scale(params)


def motor_signal(relative: npt.ArrayLike, factor: float) -> np.ndarray:
    """The signal PX4 sends a motor for a relative thrust, with its motor
    model THR_MDL_FAC = `factor` in [0, 1] (`FunctionMotors::updateValues`:
    the root of factor s^2 + (1 - factor) s = relative with the sign of the
    relative thrust)."""
    if not 0.0 <= factor <= 1.0:
        raise ValueError("the thrust model factor must be in [0, 1]")
    x = np.asarray(relative, dtype=float)
    if factor <= FLT_EPSILON:
        return x.copy()
    a, b = factor, 1.0 - factor
    half = b / (2.0 * a)
    half_squared = b * b / (4.0 * a * a)
    up = -half + np.sqrt(np.maximum(half_squared + x / a, 0.0))
    down = half - np.sqrt(np.maximum(half_squared - x / a, 0.0))
    return np.where(x > FLT_EPSILON, up, np.where(x < -FLT_EPSILON, down, x))


def relative_thrust(signal: npt.ArrayLike, factor: float) -> np.ndarray:
    """The relative thrust of a motor driven by a signal in [0, 1] that
    THR_MDL_FAC = `factor` models exactly: factor s^2 + (1 - factor) s."""
    if not 0.0 <= factor <= 1.0:
        raise ValueError("the thrust model factor must be in [0, 1]")
    s = np.asarray(signal, dtype=float)
    return factor * s**2 + (1.0 - factor) * s


def _desaturation_gain(
    vector: np.ndarray, setpoint: np.ndarray, low: float, high: float
) -> float:
    """How far along `vector` to move the setpoint to reduce its saturation
    as much as possible (`computeDesaturationGain`): the most negative and the
    most positive of the moves that bring each saturated output back to its
    limit, added; outputs that `vector` barely moves are not used."""
    k_min = k_max = 0.0
    for i in range(len(setpoint)):
        if abs(vector[i]) < WEAK_EFFECTIVENESS:
            continue
        if setpoint[i] < low:
            k = (low - setpoint[i]) / vector[i]
            k_min, k_max = min(k_min, k), max(k_max, k)
        if setpoint[i] > high:
            k = (high - setpoint[i]) / vector[i]
            k_min, k_max = min(k_min, k), max(k_max, k)
    return k_min + k_max


def _desaturate(
    setpoint: np.ndarray,
    vector: np.ndarray,
    low: float,
    high: float,
    increase_only: bool = False,
) -> np.ndarray:
    """PX4's `desaturateActuators`: move the setpoint along `vector` by the
    desaturation gain, then by half the gain that is left. With
    `increase_only` a negative first gain leaves it as it is (used with the
    thrust's vector, whose entries are negative: only less thrust)."""
    gain = _desaturation_gain(vector, setpoint, low, high)
    if increase_only and gain < 0.0:
        return setpoint
    setpoint = setpoint + gain * vector
    gain = 0.5 * _desaturation_gain(vector, setpoint, low, high)
    return setpoint + gain * vector


def allocate(mix: np.ndarray, control: npt.ArrayLike) -> np.ndarray:
    """PX4's sequential desaturation without airmode (`mixAirmodeDisabled`):
    the rotors' outputs (n,) for a control setpoint (6,) [roll, pitch, yaw
    torque, x, y, z force] (normalised; the thrust is -z), before PX4 clips
    them to [0, 1]."""
    control = np.asarray(control, dtype=float)
    low, high = 0.0, 1.0
    setpoint = (
        mix[:, ROLL] * control[ROLL]
        + mix[:, PITCH] * control[PITCH]
        + mix[:, THRUST_X] * control[THRUST_X]
        + mix[:, THRUST_Y] * control[THRUST_Y]
        + mix[:, THRUST_Z] * control[THRUST_Z]
    )
    setpoint = _desaturate(setpoint, mix[:, THRUST_Z], low, high, increase_only=True)
    setpoint = _desaturate(setpoint, mix[:, ROLL], low, high)
    setpoint = _desaturate(setpoint, mix[:, PITCH], low, high)
    # Yaw, added on its own (mixYaw): it may use some headroom above full thrust.
    setpoint = setpoint + mix[:, YAW] * control[YAW]
    yaw_high = high + (high - low) * MINIMUM_YAW_MARGIN
    setpoint = _desaturate(setpoint, mix[:, YAW], low, yaw_high)
    return _desaturate(setpoint, mix[:, THRUST_Z], low, high, increase_only=True)


@dataclass(frozen=True)
class Allocation:
    """PX4's allocation for one vehicle: its effectiveness matrix (6, n), the
    scales of the normalisation (6,) and the mix (n, 6)."""

    effectiveness: np.ndarray
    scale: np.ndarray
    mix: np.ndarray

    @classmethod
    def of(cls, params: MultirotorParams) -> "Allocation":
        matrix = effectiveness(params)
        return cls(
            matrix, allocation_scale(np.linalg.pinv(matrix)), normalized_mix(matrix)
        )

    def outputs(self, control: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The rotors' relative thrusts (n,) in [0, 1] for a control setpoint
        (6,), and the torque the allocation could not give (3,), normalised
        (control setpoint minus the allocated control, (B u) * scale, as
        PX4's ControlAllocator reports it)."""
        outputs = np.clip(allocate(self.mix, control), 0.0, 1.0)
        allocated = (self.effectiveness @ outputs) * self.scale
        return outputs, np.asarray(control, dtype=float)[:3] - allocated[:3]


def saturation_flags(unallocated: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Which axes the allocation saturated upwards and downwards (3,), as the
    rate controller reads them from PX4's control_allocator_status: none when
    the torque was achieved (|unallocated|^2 < 1e-6), else the sign of each
    axis's unallocated torque beyond float32's epsilon."""
    unallocated = np.asarray(unallocated, dtype=float)
    achieved = np.sum(unallocated**2, axis=-1, keepdims=True) < 1e-6
    positive = (unallocated > FLT_EPSILON) & ~achieved
    negative = (unallocated < -FLT_EPSILON) & ~achieved
    return positive, negative


# --- PX4's rate loop ----------------------------------------------------------

# The integral grows less with large errors: factor 1 - (e / this)^2
# (RateControl::updateIntegral).
INTEGRAL_ERROR_SCALE = np.radians(400.0)

# PX4 keeps the rate loop's step within these limits [s] (MulticopterRateControl).
MIN_LOOP_DT, MAX_LOOP_DT = 0.000125, 0.02


def _per_axis(value: npt.ArrayLike, name: str) -> tuple[float, float, float]:
    """Validate a per-axis value [roll, pitch, yaw]: 3 finite values >= 0, as a
    tuple (the parameters compare and hash as plain numbers)."""
    values = np.array(value, dtype=float)
    if values.shape != (3,) or np.any(values < 0.0) or not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must be 3 values >= 0")
    return (float(values[0]), float(values[1]), float(values[2]))


@dataclass(frozen=True)
class PX4RateParams:
    """PX4's parameters of the multirotor rate loop, per axis [roll, pitch,
    yaw]. The defaults are PX4's (main at b5f21ea:
    `mc_rate_control_params.yaml`, `imu_gyro_parameters.yaml`), which SITL
    flies the Iris with; a real drone's are read from its PX4.

    p, i, d, ff: MC_ROLLRATE_P ... MC_YAWRATE_FF (torque, normalised, per
        rad/s, per rad, per rad/s^2 and per rad/s);
    k: MC_ROLLRATE_K ...: multiplies p, i and d (the ideal form of the PID);
    integral_limit: MC_RR_INT_LIM, MC_PR_INT_LIM, MC_YR_INT_LIM;
    yaw_torque_cutoff: MC_YAW_TQ_CUTOFF [Hz] (0: no filter);
    gyro_cutoff: IMU_GYRO_CUTOFF [Hz];
    dgyro_cutoff: IMU_DGYRO_CUTOFF [Hz], the D term's filter;
    thrust_model_factor: THR_MDL_FAC, as set for the vehicle's motors (1 for
        Jineta's rotors, whose speed follows the signal).
    """

    p: tuple[float, float, float] = (0.15, 0.15, 0.2)
    i: tuple[float, float, float] = (0.2, 0.2, 0.1)
    d: tuple[float, float, float] = (0.003, 0.003, 0.0)
    ff: tuple[float, float, float] = (0.0, 0.0, 0.0)
    k: tuple[float, float, float] = (1.0, 1.0, 1.0)
    integral_limit: tuple[float, float, float] = (0.3, 0.3, 0.3)
    yaw_torque_cutoff: float = 2.0
    gyro_cutoff: float = 40.0
    dgyro_cutoff: float = 20.0
    thrust_model_factor: float = 1.0

    def __post_init__(self) -> None:
        for name in ("p", "i", "d", "ff", "k", "integral_limit"):
            object.__setattr__(self, name, _per_axis(getattr(self, name), name))
        for name in ("yaw_torque_cutoff", "gyro_cutoff", "dgyro_cutoff"):
            if not getattr(self, name) >= 0.0:
                raise ValueError(f"{name} must be >= 0")
        if not 0.0 <= self.thrust_model_factor <= 1.0:
            raise ValueError("thrust_model_factor must be in [0, 1]")

    @property
    def kp(self) -> np.ndarray:
        return np.array(self.k) * np.array(self.p)

    @property
    def ki(self) -> np.ndarray:
        return np.array(self.k) * np.array(self.i)

    @property
    def kd(self) -> np.ndarray:
        return np.array(self.k) * np.array(self.d)

    @property
    def feedforward(self) -> np.ndarray:
        return np.array(self.ff)

    @property
    def limit(self) -> np.ndarray:
        return np.array(self.integral_limit)

    def scaled(self, factor: float) -> "PX4RateParams":
        """The same loop with every K times `factor` (a faster or slower loop,
        as tuning MC_*RATE_K does)."""
        return replace(self, k=tuple(np.array(self.k) * factor))

    def to_px4(self) -> dict[str, float]:
        """The parameters by PX4's names (`PX4_NAMES`)."""
        values = {}
        for field_name, names in PX4_NAMES.items():
            value = getattr(self, field_name)
            if isinstance(names, tuple):
                values.update(zip(names, map(float, value), strict=True))
            else:
                values[names] = float(value)
        return values

    @classmethod
    def from_px4(cls, values: Mapping[str, float]) -> "PX4RateParams":
        """The parameters from PX4's names; a name left out keeps PX4's
        default, and a name that is not one of `PX4_NAMES` is an error."""
        unknown = sorted(set(values) - set(px4_parameter_names()))
        if unknown:
            raise ValueError(f"not a parameter of PX4's rate loop: {unknown[0]}")
        default = cls().to_px4()
        merged = {**default, **{name: float(v) for name, v in values.items()}}
        fields: dict[str, Any] = {}
        for field_name, names in PX4_NAMES.items():
            if isinstance(names, tuple):
                fields[field_name] = tuple(merged[name] for name in names)
            else:
                fields[field_name] = merged[names]
        return cls(**fields)


def _axes(stem: str) -> tuple[str, str, str]:
    return tuple(f"MC_{axis}RATE_{stem}" for axis in ("ROLL", "PITCH", "YAW"))


# PX4's names of each field of `PX4RateParams` (per axis: roll, pitch, yaw).
PX4_NAMES: dict[str, str | tuple[str, ...]] = {
    "p": _axes("P"),
    "i": _axes("I"),
    "d": _axes("D"),
    "ff": _axes("FF"),
    "k": _axes("K"),
    "integral_limit": ("MC_RR_INT_LIM", "MC_PR_INT_LIM", "MC_YR_INT_LIM"),
    "yaw_torque_cutoff": "MC_YAW_TQ_CUTOFF",
    "gyro_cutoff": "IMU_GYRO_CUTOFF",
    "dgyro_cutoff": "IMU_DGYRO_CUTOFF",
    "thrust_model_factor": "THR_MDL_FAC",
}


def px4_parameter_names() -> list[str]:
    """Every PX4 parameter `PX4RateParams` holds, in its order."""
    names: list[str] = []
    for value in PX4_NAMES.values():
        names.extend(value if isinstance(value, tuple) else (value,))
    return names


def butterworth(sample_rate: float, cutoff: float) -> np.ndarray:
    """The coefficients [b0, b1, b2, a1, a2] of PX4's second-order low-pass
    filter (`LowPassFilter2p::set_cutoff_frequency`: Butterworth by the
    bilinear transform); [1, 0, 0, 0, 0] (no filtering) when the cutoff is
    not between 0 and half the sample rate, as PX4 disables it."""
    if not (sample_rate > 0.0 and 0.0 < cutoff < sample_rate / 2.0):
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    cutoff = max(cutoff, sample_rate * 0.001)
    ohm = np.tan(np.pi * cutoff / sample_rate)
    c = 1.0 + 2.0 * np.cos(np.pi / 4.0) * ohm + ohm * ohm
    b0 = ohm * ohm / c
    a1 = 2.0 * (ohm * ohm - 1.0) / c
    a2 = (1.0 - 2.0 * np.cos(np.pi / 4.0) * ohm + ohm * ohm) / c
    return np.array([b0, 2.0 * b0, b0, a1, a2])


def alpha(sample_interval: float, cutoff: float) -> float:
    """The weight of a new sample in PX4's first-order low-pass filter
    (`AlphaFilter`: alpha = dt / (tau + dt), tau = 1 / (2 pi cutoff)); 1 (no
    filtering) for a cutoff <= 0."""
    if cutoff <= FLT_EPSILON:
        return 1.0
    tau = 1.0 / (2.0 * np.pi * cutoff)
    return sample_interval / (tau + sample_interval)


def dgyro_alpha(sample_rate: float, cutoff: float) -> float:
    """The D term's filter weight: as `alpha`, and 1 (off) when the cutoff is
    not between 0 and half the sample rate (`AlphaFilter::setCutoffFreq`
    refuses it and VehicleAngularVelocity then sets alpha to 1)."""
    if not (sample_rate > 0.0 and 0.0 < cutoff < sample_rate / 2.0):
        return 1.0
    return alpha(1.0 / sample_rate, cutoff)


@dataclass
class PX4RateController:
    """PX4's rate loop for one vehicle: rate setpoints [rad/s] and a
    normalised thrust -> the rotors' relative thrusts (see the module).

    params: the vehicle PX4 is set up for (its allocation, CA_ROTOR*);
    px4: PX4's parameters of the loop;
    dt: the loop's period [s], the gyro's sample interval.

    Its memory: the gyro filter's two delay elements, the last filtered
    rate, the filtered angular acceleration, the integral, the yaw torque's
    filter and the axes the last allocation saturated.
    """

    params: MultirotorParams
    px4: PX4RateParams
    dt: float
    allocation: Allocation = field(init=False, repr=False)
    lowpass: np.ndarray = field(init=False, repr=False)
    dgyro: float = field(init=False, repr=False)
    yaw_alpha: float = field(init=False, repr=False)
    delay: np.ndarray = field(init=False)  # (2, 3) gyro filter's delay elements
    rate: np.ndarray = field(init=False)  # (3,) last filtered rate [rad/s]
    acceleration: np.ndarray = field(init=False)  # (3,) filtered [rad/s^2]
    integral: np.ndarray = field(init=False)  # (3,) normalised torque
    yaw_torque: float = field(init=False)  # the yaw filter's output
    saturated_up: np.ndarray = field(init=False)  # (3,) bool
    saturated_down: np.ndarray = field(init=False)  # (3,) bool

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        self.allocation = Allocation.of(self.params)
        rate = 1.0 / self.dt
        self.lowpass = butterworth(rate, self.px4.gyro_cutoff)
        self.dgyro = dgyro_alpha(rate, self.px4.dgyro_cutoff)
        self.yaw_alpha = alpha(
            np.clip(self.dt, MIN_LOOP_DT, MAX_LOOP_DT), self.px4.yaw_torque_cutoff
        )
        self.reset()

    def reset(self, rate: npt.ArrayLike = (0.0, 0.0, 0.0)) -> None:
        """Start again with the vehicle turning at `rate` (at rest by default):
        the gyro filter settled on it (PX4 resets it to the sample), no
        acceleration, no integral, no saturation."""
        rate = np.asarray(rate, dtype=float)
        a1, a2 = self.lowpass[3:]
        self.delay = np.tile(rate / (1.0 + a1 + a2), (2, 1))
        self.rate = rate.copy()
        self.acceleration = np.zeros(3)
        self.integral = np.zeros(3)
        self.yaw_torque = 0.0
        self.saturated_up = np.zeros(3, dtype=bool)
        self.saturated_down = np.zeros(3, dtype=bool)

    def filter(self, gyro: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """One gyro sample [rad/s] through PX4's filters: the filtered rate and
        the filtered angular acceleration (3,) each."""
        b0, b1, b2, a1, a2 = self.lowpass
        newest = np.asarray(gyro, dtype=float) - self.delay[0] * a1 - self.delay[1] * a2
        rate = newest * b0 + self.delay[0] * b1 + self.delay[1] * b2
        self.delay = np.array([newest, self.delay[0]])
        raw = (rate - self.rate) / self.dt
        self.acceleration = self.acceleration + self.dgyro * (raw - self.acceleration)
        self.rate = rate
        return rate, self.acceleration

    def torque(
        self, rate_setpoint: npt.ArrayLike, rate: np.ndarray, landed: bool
    ) -> np.ndarray:
        """The normalised torque (3,) for the filtered rate and acceleration,
        and the integral's update (none while landed)."""
        px4 = self.px4
        setpoint = np.asarray(rate_setpoint, dtype=float)
        error = setpoint - rate
        torque = (
            px4.kp * error
            + self.integral
            - px4.kd * self.acceleration
            + px4.feedforward * setpoint
        )
        if not landed:
            e = np.where(self.saturated_up, np.minimum(error, 0.0), error)
            e = np.where(self.saturated_down, np.maximum(e, 0.0), e)
            factor = np.maximum(0.0, 1.0 - (e / INTEGRAL_ERROR_SCALE) ** 2)
            dt = np.clip(self.dt, MIN_LOOP_DT, MAX_LOOP_DT)
            self.integral = np.clip(
                self.integral + factor * px4.ki * e * dt,
                -px4.limit,
                px4.limit,
            )
        self.yaw_torque += self.yaw_alpha * (torque[2] - self.yaw_torque)
        torque[2] = self.yaw_torque
        return torque

    def update(
        self,
        rate_setpoint: npt.ArrayLike,
        thrust: float,
        gyro: npt.ArrayLike,
        landed: bool = False,
    ) -> np.ndarray:
        """The rotors' relative thrusts (n,) in [0, 1] for rate setpoints
        [rad/s] and a normalised thrust, given a gyro sample [rad/s]: one cycle
        of PX4's loop (filters, PID, yaw filter, allocation)."""
        rate, _ = self.filter(gyro)
        torque = self.torque(rate_setpoint, rate, landed)
        control = np.zeros(6)
        control[:3] = torque
        control[THRUST_Z] = -thrust
        outputs, unallocated = self.allocation.outputs(control)
        self.saturated_up, self.saturated_down = saturation_flags(unallocated)
        return outputs


@dataclass
class PX4RatePilot:
    """A rate pilot whose rate loop is PX4's: the hook `RatePilot` is, with
    the same commands (`thrust_command` [N], `rate_command` [rad/s]) and the
    same `landed` rule (no integration on the ground; take-off when the
    commanded thrust exceeds the weight; PX4 decides it with its land
    detector, which is slower). The thrust is normalised as PX4's allocation
    means it (`normalized_thrust`), and each rotor is sent the signal for its
    relative thrust: a rotor speed of signal times its maximum.

    `gyro_noise` [rad/s] (default 0): the standard deviation of white noise
    added to the true rate for the loop's gyro, drawn from `rng`.
    """

    vehicle: Multirotor
    px4: PX4RateParams
    dt: float
    thrust_command: float = 0.0
    rate_command: np.ndarray = field(default_factory=lambda: np.zeros(3))
    landed: bool = False
    gyro_noise: float = 0.0
    rng: np.random.Generator = field(default_factory=np.random.default_rng)
    rate_loop: PX4RateController = field(init=False, repr=False)
    scale: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rate_loop = PX4RateController(self.vehicle.params, self.px4, self.dt)
        self.scale = thrust_scale(self.vehicle.params)

    def reset(self) -> None:
        """Start the loop again, the vehicle at rest."""
        self.rate_loop.reset()

    def __call__(self, t: float, state: np.ndarray) -> None:
        """The pre_step hook: update the rotor speed commands of the vehicle."""
        if self.landed:
            weight = self.vehicle.params.mass * GRAVITY
            if self.thrust_command > weight:
                self.landed = False
        gyro = state[10:13]
        if self.gyro_noise > 0.0:
            gyro = gyro + self.rng.normal(0.0, self.gyro_noise, 3)
        relative = self.rate_loop.update(
            self.rate_command, self.thrust_command / self.scale, gyro, self.landed
        )
        signal = motor_signal(relative, self.px4.thrust_model_factor)
        self.vehicle.rotor_speed_command = signal * self.vehicle.params.max_rotor_speed
