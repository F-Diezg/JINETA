"""Multirotor flight control: discrete loops run from the simulation pre_step.

Cascade, outer to inner: velocity -> attitude -> body rate -> mixer -> rotor speeds.
Each loop runs once per simulation step with the state at the start of the step,
and its output is held for the whole step (zero-order hold, see core.simulation).

Two hooks fly a vehicle: `Autopilot` (velocity and heading commands, the whole
cascade) and `RatePilot` (collective thrust and body rates through the rate loop
alone: what a policy commands, and what PX4 accepts from a companion computer).
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from jineta.core import quaternion
from jineta.core.environment import GRAVITY
from jineta.core.vector import cross
from jineta.jinete.multirotor import Multirotor, MultirotorParams


def _axis_gains(value: npt.ArrayLike, name: str) -> np.ndarray:
    """Validate a per-axis gain ([roll, pitch, yaw] or [north, east, down]): 3 values
    >= 0, read-only copy."""
    gains = np.array(value, dtype=float)
    if gains.shape != (3,) or np.any(gains < 0.0):
        raise ValueError(f"{name} must be 3 values >= 0")
    gains.setflags(write=False)
    return gains


@dataclass(frozen=True)
class RateGains:
    """Gains of the body-rate loop, one value per axis [roll, pitch, yaw].

    The loop asks for an angular acceleration alpha = kp * e + ki * integral(e), with
    e = omega_cmd - omega, so the gains do not depend on the vehicle inertia.
    - kp [1/s]: with P only, each axis is a first-order system, time constant 1/kp.
    - ki [1/s^2]: with PI the axis follows s^2 + kp s + ki = 0; ki = kp^2 / 4 gives
      critical damping (fastest response without overshoot).
    - integral_limit [rad/s^2]: the integral term is clamped to +-this (anti-windup).
    """

    kp: np.ndarray
    ki: np.ndarray
    integral_limit: np.ndarray

    def __post_init__(self) -> None:
        for name in ("kp", "ki", "integral_limit"):
            object.__setattr__(self, name, _axis_gains(getattr(self, name), name))


@dataclass
class RateController:
    """Body-rate loop: [p, q, r] command + total thrust -> rotor speed commands.

    moment = I @ alpha + omega x (I @ omega). The second term cancels the gyroscopic
    coupling of Euler's equations, so each axis behaves as omega_dot = alpha.
    The moments and the thrust go through the mixer (with its clipping) and become
    rotor speeds at the reference density; the real density effect is left for the
    integral term to absorb, as on a real vehicle.
    """

    params: MultirotorParams
    gains: RateGains
    dt: float  # control period [s]: the simulation step, the loop runs every step
    integral: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        self.reset()

    def reset(self) -> None:
        """Forget the accumulated integral (for example before a new run)."""
        self.integral = np.zeros(3)

    def update(
        self, rate_command: npt.ArrayLike, thrust_command: float, state: np.ndarray
    ) -> np.ndarray:
        """Rotor speed commands [rad/s] for the commanded body rates [rad/s] and
        total thrust [N], given the 13-element state at the start of the step."""
        omega = state[10:13]
        error = np.asarray(rate_command, dtype=float) - omega
        limit = self.gains.integral_limit
        self.integral = np.clip(
            self.integral + self.gains.ki * error * self.dt, -limit, limit
        )
        angular_acceleration = self.gains.kp * error + self.integral

        inertia = self.params.inertia
        moment = inertia @ angular_acceleration + cross(omega, inertia @ omega)
        thrusts = self.params.rotor_thrusts([thrust_command, *moment])
        return self.params.rotor_speeds_for(thrusts)


@dataclass(frozen=True)
class AttitudeGains:
    """Gains of the attitude loop, one value per axis [roll, pitch, yaw].

    - kp [1/s]: rate command = -kp * attitude error (rotation vector). Over a rate
      loop with P gain kp_rate, each axis follows s^2 + kp_rate s + kp_rate kp = 0;
      kp = kp_rate / 4 gives critical damping.
    - rate_limit [rad/s]: the rate command is clipped to +-this.
    """

    kp: np.ndarray
    rate_limit: np.ndarray

    def __post_init__(self) -> None:
        for name in ("kp", "rate_limit"):
            object.__setattr__(self, name, _axis_gains(getattr(self, name), name))


@dataclass
class AttitudeController:
    """Attitude loop: commanded attitude quaternion -> body-rate command.

    The error is q_err = conj(q_cmd) ⊗ q: the rotation that takes the commanded
    attitude to the actual one, expressed in body axes. As a rotation vector theta
    (the short way, < 180 degrees), the body rates change it at d(theta)/dt ~ omega,
    so omega_cmd = -kp * theta turns the body back towards the command.
    """

    gains: AttitudeGains

    def update(self, attitude_command: np.ndarray, state: np.ndarray) -> np.ndarray:
        """Body-rate command [rad/s] for the commanded attitude (quaternion
        BODY -> NED), given the 13-element state."""
        error = quaternion.multiply(quaternion.conjugate(attitude_command), state[6:10])
        rate_command = -self.gains.kp * quaternion.to_rotation_vector(error)
        limit = self.gains.rate_limit
        return np.clip(rate_command, -limit, limit)


@dataclass(frozen=True)
class PositionGains:
    """Gain of the position loop, per axis [north, east, down]: the velocity
    command [m/s] per metre of position error, kp [1/s] (PX4's MPC_XY_P and
    MPC_Z_P, in the same units). Used by the automatic teacher of phase 16,
    which adds the velocity of its path to it, as PX4's position controller
    adds its feed-forward."""

    kp: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "kp", _axis_gains(self.kp, "kp"))


# PX4's defaults (PX4-Autopilot main at 5e6c9a6, December 2026:
# src/modules/mc_pos_control/multicopter_position_control_gain_params.yaml,
# MPC_XY_P 0.95, MPC_Z_P 1.0): a drone file without its own takes these.
PX4_POSITION_GAINS = PositionGains(kp=[0.95, 0.95, 1.0])


@dataclass(frozen=True)
class VelocityGains:
    """Gains and limits of the velocity loop. Per-axis values are [north, east, down].

    - kp [1/s] and ki [1/s^2]: acceleration command a = kp * e + ki * integral(e),
      with e = v_cmd - v in NED (the same units as the PX4 MPC_*_VEL_*_ACC gains).
    - integral_limit [m/s^2]: clamp on the integral term (anti-windup).
    - max_tilt [rad]: largest angle between the thrust axis and the vertical.
    - thrust_range: (min, max) total thrust as fractions of the vehicle maximum. The
      minimum keeps the thrust axis defined; the margin below 1 leaves rotor thrust
      for the attitude control.
    """

    kp: np.ndarray
    ki: np.ndarray
    integral_limit: np.ndarray
    max_tilt: float
    thrust_range: tuple[float, float] = (0.1, 0.9)

    def __post_init__(self) -> None:
        for name in ("kp", "ki", "integral_limit"):
            object.__setattr__(self, name, _axis_gains(getattr(self, name), name))
        if not 0.0 < self.max_tilt < np.pi / 2:
            raise ValueError("max_tilt must be between 0 and pi/2 rad")
        low, high = self.thrust_range
        if not 0.0 < low < high <= 1.0:
            raise ValueError("thrust_range must satisfy 0 < min < max <= 1")


@dataclass
class VelocityController:
    """Velocity loop: NED velocity command + heading -> attitude + total thrust.

    1. Acceleration command a from the velocity error (PI, NED).
    2. Thrust vector the rotors must produce: F = m (a - g), with g = [0, 0, g] in
       NED (hovering needs F = [0, 0, -m g], straight up).
    3. Limits, vertical first: the upward part is kept within the thrust range and
       the horizontal part is shortened so that the tilt stays below max_tilt and
       the total thrust below its maximum.
    4. Attitude: the body z axis points against F (thrust acts along -z_body), the
       nose as close as possible to the commanded heading.
    5. Total thrust = F projected on the current thrust axis, so that the vehicle
       does not push in a wrong direction while its attitude is still turning.
    """

    params: MultirotorParams
    gains: VelocityGains
    dt: float  # control period [s]
    integral: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.dt <= 0.0:
            raise ValueError("dt must be > 0")
        self.reset()

    def reset(self) -> None:
        """Forget the accumulated integral."""
        self.integral = np.zeros(3)

    @property
    def max_thrust(self) -> float:
        """Largest total thrust the loop will ask for [N]."""
        total = len(self.params.rotors) * self.params.max_rotor_thrust
        return self.gains.thrust_range[1] * total

    def update(
        self, velocity_command: npt.ArrayLike, yaw_command: float, state: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Attitude command (quaternion BODY -> NED) and total thrust [N] for the
        commanded NED velocity [m/s] and heading [rad], given the 13-element state."""
        error = np.asarray(velocity_command, dtype=float) - state[3:6]
        limit = self.gains.integral_limit
        self.integral = np.clip(
            self.integral + self.gains.ki * error * self.dt, -limit, limit
        )
        acceleration = self.gains.kp * error + self.integral

        thrust_ned = self.params.mass * (acceleration - np.array([0.0, 0.0, GRAVITY]))
        thrust_ned = self._limit(thrust_ned)

        body_z = -thrust_ned / np.linalg.norm(thrust_ned)
        attitude_command = _attitude_from(body_z, yaw_command)

        current_body_z = quaternion.to_matrix(state[6:10])[:, 2]
        thrust = max(float(thrust_ned @ -current_body_z), 0.0)
        return attitude_command, thrust

    def _limit(self, thrust_ned: np.ndarray) -> np.ndarray:
        """Apply the thrust and tilt limits, keeping the vertical part first."""
        total = len(self.params.rotors) * self.params.max_rotor_thrust
        low, high = self.gains.thrust_range
        up = np.clip(-thrust_ned[2], low * total, high * total)
        horizontal = thrust_ned[0:2]
        max_horizontal = min(
            up * np.tan(self.gains.max_tilt), np.sqrt((high * total) ** 2 - up**2)
        )
        size = np.linalg.norm(horizontal)
        if size > max_horizontal:
            horizontal = horizontal * (max_horizontal / size)
        return np.array([horizontal[0], horizontal[1], -up])


def _attitude_from(body_z: np.ndarray, yaw: float) -> np.ndarray:
    """Quaternion whose body z axis is `body_z` (NED, unit) and whose nose points as
    close as possible to the heading `yaw` [rad, clockwise from North]."""
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    body_y = cross(body_z, heading)
    body_y = body_y / np.linalg.norm(body_y)
    body_x = cross(body_y, body_z)
    return quaternion.from_matrix(np.column_stack([body_x, body_y, body_z]))


@dataclass(frozen=True)
class LandDetection:
    """When the autopilot takes off and when it decides it has landed.

    Take-off: a vehicle on the ground takes off when it is asked to climb faster
    than `takeoff_speed` [m/s].
    Landing: a flying vehicle has landed when, for `hold_time` [s] in a row, it
    moves slower than `max_speed` [m/s] while the velocity loop asks for less than
    `thrust_fraction` of its weight. A vehicle in the air cannot do that for long:
    with 70 % of its weight in thrust it falls faster and faster (0.3 g), past
    0.1 m/s in a few hundredths of a second. Only the floor holding it up can. (A
    vehicle asked to climb asks for more than its weight, so it never qualifies.)
    These are the quantities a real autopilot has (its velocity estimate and its
    own thrust command), not the contact force, which no sensor measures.
    """

    takeoff_speed: float = 0.2
    max_speed: float = 0.1
    thrust_fraction: float = 0.7
    hold_time: float = 0.5

    def __post_init__(self) -> None:
        if not self.takeoff_speed > 0.0:
            raise ValueError("takeoff_speed must be > 0")
        if not self.max_speed > 0.0:
            raise ValueError("max_speed must be > 0")
        if not 0.0 < self.thrust_fraction < 1.0:
            raise ValueError("thrust_fraction must be in (0, 1)")
        if not self.hold_time > 0.0:
            raise ValueError("hold_time must be > 0")


@dataclass(frozen=True)
class MultirotorGains:
    """All the gains of the cascade for one vehicle profile, and its land
    detection. The position loop's (phase 16) are PX4's defaults unless
    given."""

    rate: RateGains
    attitude: AttitudeGains
    velocity: VelocityGains
    land: LandDetection = LandDetection()
    position: PositionGains = PX4_POSITION_GAINS


@dataclass
class Autopilot:
    """Velocity autopilot: the whole cascade in one pre_step hook.

    Set `velocity_command` (NED [m/s]) and `yaw_command` ([rad]); pass the autopilot
    itself as `pre_step` to `run`. Each call runs velocity -> attitude -> rate and
    writes the rotor speed commands into the vehicle.

    On the ground (`landed`): the motors are stopped and every integrator is held at
    zero, so waiting on the ground leaves nothing behind (an integrator charged
    against the floor would make the take-off late or crooked). Asked to climb
    faster than the take-off speed, it takes off with the loops starting from zero.
    In flight it watches for a landing (see `LandDetection`) and, once landed,
    stops the motors. A vehicle that starts on the floor is built with
    `landed=True`; the default, False, is a vehicle already in the air.
    """

    vehicle: Multirotor
    gains: MultirotorGains
    dt: float  # control period [s]: the simulation step
    velocity_command: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw_command: float = 0.0
    landed: bool = False
    velocity_loop: VelocityController = field(init=False, repr=False)
    attitude_loop: AttitudeController = field(init=False, repr=False)
    rate_loop: RateController = field(init=False, repr=False)

    def __post_init__(self) -> None:
        params = self.vehicle.params
        self.velocity_loop = VelocityController(params, self.gains.velocity, self.dt)
        self.attitude_loop = AttitudeController(self.gains.attitude)
        self.rate_loop = RateController(params, self.gains.rate, self.dt)
        self._still_time = 0.0  # how long the landing conditions have held [s]

    def reset(self) -> None:
        """Forget the integrators and the landing timer."""
        self.velocity_loop.reset()
        self.rate_loop.reset()
        self._still_time = 0.0

    def __call__(self, t: float, state: np.ndarray) -> None:
        """The pre_step hook: update the rotor speed commands of the vehicle."""
        land = self.gains.land
        if self.landed:
            self.reset()
            if self.velocity_command[2] < -land.takeoff_speed:
                self.landed = False  # take off, from clean integrators
            else:
                self.vehicle.rotor_speed_command = np.zeros(
                    len(self.vehicle.params.rotors)
                )
                return

        attitude_command, thrust = self.velocity_loop.update(
            self.velocity_command, self.yaw_command, state
        )
        rate_command = self.attitude_loop.update(attitude_command, state)
        self.vehicle.rotor_speed_command = self.rate_loop.update(
            rate_command, thrust, state
        )

        weight = self.vehicle.params.mass * GRAVITY
        still = (
            np.linalg.norm(state[3:6]) < land.max_speed
            and thrust < land.thrust_fraction * weight
        )
        self._still_time = self._still_time + self.dt if still else 0.0
        if self._still_time >= land.hold_time:
            self.landed = True  # from the next step: motors stopped, loops reset


@dataclass
class RatePilot:
    """Rate pilot: collective thrust and body rates in one pre_step hook.

    Set `thrust_command` (total thrust [N]) and `rate_command` ([p, q, r] [rad/s]);
    pass the pilot itself as `pre_step` to `run`. Each call runs the rate loop and
    writes the rotor speed commands into the vehicle. This is the entry point of a
    policy: the setpoint a real PX4 autopilot accepts in offboard mode.

    On the ground (`landed`), as in PX4, the rate loop does not integrate: the
    integral is reset before and after each update, so a vehicle standing on the
    floor while asked to turn (which the floor does not let it do) charges nothing,
    and its take-off starts from a clean loop. The motors do follow the commands (a
    thrust below the weight leaves the vehicle on its gear). It takes off when the
    commanded thrust exceeds its weight (it could not leave the floor with less).
    It never goes back to `landed` by itself: whoever puts the vehicle back on the
    floor sets it (in a lap, touching the floor after take-off is a crash anyway).
    The default, False, is a vehicle already in the air.
    """

    vehicle: Multirotor
    gains: RateGains
    dt: float  # control period [s]: the simulation step
    thrust_command: float = 0.0
    rate_command: np.ndarray = field(default_factory=lambda: np.zeros(3))
    landed: bool = False
    rate_loop: RateController = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.rate_loop = RateController(self.vehicle.params, self.gains, self.dt)

    def reset(self) -> None:
        """Forget the rate loop's integral."""
        self.rate_loop.reset()

    def __call__(self, t: float, state: np.ndarray) -> None:
        """The pre_step hook: update the rotor speed commands of the vehicle."""
        if self.landed:
            self.reset()
            weight = self.vehicle.params.mass * GRAVITY
            if self.thrust_command > weight:
                self.landed = False  # take off, from a clean loop
        self.vehicle.rotor_speed_command = self.rate_loop.update(
            self.rate_command, self.thrust_command, state
        )
        if self.landed:
            self.reset()
