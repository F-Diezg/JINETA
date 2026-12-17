"""PX4's view of thrust: what a normalised thrust of 0..1 means in newtons.

A policy here commands a collective thrust in newtons. PX4 does not take
newtons: in offboard mode its thrust setpoint is a number between 0 and 1
(`SET_ATTITUDE_TARGET.thrust`, which PX4 puts on the body's -z axis for a
multirotor: `MavlinkReceiver::fill_thrust`). Rates need no conversion: PX4
takes body rates in rad/s about FRD axes, the axes of this project.

What the number means is decided by two stages of PX4's output chain
(PX4-Autopilot, main at commit b5f21ea, November 2026):

1. Control allocation (`src/modules/control_allocator`,
   `src/lib/control_allocation`). The effectiveness matrix B (6 x n) says
   what each rotor does at full output: rows roll, pitch, yaw moment and x, y,
   z force; for rotor i, a force ct * axis and a moment ct * (position x axis)
   - ct * km * axis (`ActuatorEffectivenessRotors::computeEffectivenessMatrix`;
   km > 0 for a counter-clockwise rotor, like `spin` = +1 here). The mix is
   its pseudo-inverse, normalised for a multirotor
   (`ControlAllocationPseudoInverse`): the roll and pitch columns by one
   common scale, the yaw column by its largest entry, each force column by the
   mean size of its non-zero entries; entries below 1e-3 are set to zero. Each
   rotor's output, mix @ (torque setpoint, thrust setpoint), is its *relative
   thrust*: 0..1 of its maximum.
2. The motor model (`src/lib/mixer_module`, parameter THR_MDL_FAC = f): a
   relative thrust x is sent to the motor controller as the signal s with
   x = f s^2 + (1 - f) s. f = 0 (PX4's default, and how SIH's rotors respond):
   thrust proportional to the signal; f = 1: to its square (a rotor whose speed
   follows the signal, thrust ~ speed^2, as Gazebo's and Jineta's do).

For a vehicle whose rotors are alike and placed so that equal thrusts make no
moment (the Iris), the thrust column of the mix is -1 for every rotor: a
normalised thrust t makes every rotor give t of its maximum, and the collective
thrust is t times all rotors at full thrust (`thrust_scale`). PX4 then hovers
at t = m g / that (`hover_thrust`), the value its MPC_THR_HOVER should settle
at for the vehicle. Not modelled here: PX4's desaturation when a rotor
saturates (`ControlAllocationSequentialDesaturation`), and its dropping of
dependent axes (none on a flat multirotor, whose x and y force rows are
zero).
"""

import numpy as np
import numpy.typing as npt

from jineta.core.environment import GRAVITY
from jineta.jinete.multirotor import MultirotorParams

# The six axes of PX4's control allocation, in its order.
ROLL, PITCH, YAW, THRUST_X, THRUST_Y, THRUST_Z = range(6)

# A rotor thrusts along the body's -z axis (up, for a level drone).
ROTOR_AXIS = np.array([0.0, 0.0, -1.0])

# PX4 sets the mix's entries smaller than this to zero.
SMALL_MIX_ENTRY = 1e-3


def effectiveness(params: MultirotorParams) -> np.ndarray:
    """PX4's effectiveness matrix (6, n) for the vehicle: column i is what
    rotor i does at its full thrust (moments [N·m] about the centre of mass,
    then forces [N], body FRD axes), built as PX4 builds it with ct = the
    rotor's maximum thrust and km = spin * moment constant."""
    ct = params.max_rotor_thrust
    columns = []
    for rotor in params.rotors:
        km = rotor.spin * params.moment_constant
        force = ct * ROTOR_AXIS
        moment = ct * np.cross(rotor.position, ROTOR_AXIS) - ct * km * ROTOR_AXIS
        columns.append(np.concatenate([moment, force]))
    return np.array(columns).T


def normalized_mix(matrix: npt.ArrayLike) -> np.ndarray:
    """PX4's mix (n, 6) for an effectiveness matrix (6, n): its pseudo-inverse
    normalised as for a multirotor (see the module)."""
    mix = np.linalg.pinv(np.asarray(matrix, dtype=float))

    def columns_scale(column: int) -> float:
        entries = mix[:, column]
        active = np.count_nonzero(np.abs(entries) > SMALL_MIX_ENTRY)
        if active == 0:
            return 1.0
        return float(np.sqrt(np.sum(entries**2) / (active / 2.0)))

    scale = np.ones(6)
    scale[ROLL] = scale[PITCH] = max(columns_scale(ROLL), columns_scale(PITCH))
    scale[YAW] = float(np.max(mix[:, YAW]))
    scale[THRUST_Z] = 1.0
    for axis in (THRUST_Z, THRUST_Y, THRUST_X):  # z first: the others fall back to it
        sizes = np.abs(mix[:, axis])
        active = np.count_nonzero(sizes > np.finfo(np.float32).eps)
        scale[axis] = np.sum(sizes) / active if active else scale[THRUST_Z]

    if scale[ROLL] > np.finfo(np.float32).eps:
        mix[:, ROLL] /= scale[ROLL]
        mix[:, PITCH] /= scale[PITCH]
    if scale[YAW] > np.finfo(np.float32).eps:
        mix[:, YAW] /= scale[YAW]
    if scale[THRUST_X] > np.finfo(np.float32).eps:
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
    """Each rotor's relative thrust (n,) as PX4 allocates a normalised thrust
    `thrust` and a normalised torque [roll, pitch, yaw] (before desaturation
    and clipping)."""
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
    if factor <= np.finfo(np.float32).eps:
        return x.copy()
    a, b = factor, 1.0 - factor
    half = b / (2.0 * a)
    half_squared = b * b / (4.0 * a * a)
    up = -half + np.sqrt(np.maximum(half_squared + x / a, 0.0))
    down = half - np.sqrt(np.maximum(half_squared - x / a, 0.0))
    eps = np.finfo(np.float32).eps
    return np.where(x > eps, up, np.where(x < -eps, down, x))


def relative_thrust(signal: npt.ArrayLike, factor: float) -> np.ndarray:
    """The relative thrust of a motor driven by a signal in [0, 1] that
    THR_MDL_FAC = `factor` models exactly: factor s^2 + (1 - factor) s."""
    if not 0.0 <= factor <= 1.0:
        raise ValueError("the thrust model factor must be in [0, 1]")
    s = np.asarray(signal, dtype=float)
    return factor * s**2 + (1.0 - factor) * s
