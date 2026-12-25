"""The hover before the lap: how much of its thrust a drone needs to stay up.

A policy of phase 20 sees its drone's hover thrust: the normalised thrust
(PX4's: 1 is every rotor at full thrust) that holds it up, mass, propellers and
battery in one number. PX4 estimates it (`mc_hover_thrust_estimator`) but does
not send it to a companion computer: no MAVLink stream carries
`hover_thrust_estimate`, in any version from 1.14 to today's main (6b9e70c), nor
does the default list of topics for ROS 2; and it only starts above 1 m, too late
for a lap of 5 s. So it is measured here, in a flight of its own before the lap:

    python -m riendas --agent policy.npz --hover
    python -m riendas --agent policy.npz --hover-thrust 0.612

The flight (`HoverPilot`, flown by `OffboardFlight` as a lap is): the drone climbs
to `height`, settles, hovers while it is measured, and lands (PX4's Land). It is
flown with the drone's own loops, PX4's position and velocity gains by default,
which the automatic teacher flies with too, from the same samples and with the
same commands as a policy.

The measure, twice, from the thrust sent and the vertical velocity that PX4
reports:
  - `HoverThrustEstimator`, PX4's own filter: a Kalman filter with one number
    as its state, the hover thrust h. A drone pushed up with T (normalised, its
    vertical part) accelerates g T / h - g; what it is seen to accelerate says
    whether h is larger or smaller than believed. Read in PX4's source
    (`zero_order_hover_thrust_ekf.cpp`, main at 6b9e70c) and checked step by
    step against it, compiled (tests).
  - the balance of momentum over the whole hover, with nothing to tune: the
    thrust's push, minus the weight's, is what the vertical speed changed:
    the integral of g T / h - g over the time is the change of speed, so
    h = (the integral of T) / (the time + the change of upward speed / g).
Both must agree within `AGREE`, or nothing is said to be measured.

The battery sags with use: measure again with every battery, and close to the lap.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from jineta.campo.course import Course
from jineta.core import quaternion
from jineta.core.environment import GRAVITY
from jineta.escuadron.control import BatchAttitudeController, BatchVelocityController
from jineta.jinete.contact import resting_height
from jineta.jinete.px4 import hover_thrust, normalized_thrust, thrust_newtons
from jineta.picadero.schedule import thrust_span
from jineta.picadero.spaces import ActionLimits, autopilot_envelope
from jineta.picadero.world import World
from riendas.pilot import KILL, LAND, Command, Safety

AGREE = 0.02  # the filter and the balance, relative: more apart is no measure
MARGIN = 0.3  # m kept from everything above the start while hovering
STEP = 0.05  # s between two accelerations given to the filter


@dataclass
class HoverThrustEstimator:
    """PX4's hover thrust filter (`ZeroOrderHoverThrustEkf`), its names and
    defaults: `hover_thrust` the state, `variance` its variance.

    process_noise: how fast the hover thrust may drift (HTE_HT_NOISE) [1/s].
    initial_error: how wrong the first value may be, one sigma (HTE_HT_ERR_INIT).
    gate: innovations beyond this many sigmas are not used (HTE_ACC_GATE).
    limits: the values it may take (PX4 keeps it within 0.1 to 0.9).
    """

    hover_thrust: float
    process_noise: float = 0.0036
    initial_error: float = 0.1
    gate: float = 3.0
    limits: tuple[float, float] = (0.1, 0.9)
    variance: float = field(init=False)
    acceleration_variance: float = field(default=5.0, init=False)
    innovation_ratio: float = field(default=0.0, init=False)
    _residual_mean: float = field(default=0.0, init=False)
    _ratio_mean: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self.hover_thrust = float(np.clip(self.hover_thrust, *self.limits))
        self.variance = self.initial_error**2

    def update(self, dt: float, acceleration: float, thrust: float) -> float:
        """One step of `dt` [s]: the vertical acceleration seen (up, gravity
        already taken off: 0 in a hover) [m/s^2] and the normalised thrust's
        vertical part (up). Returns the new estimate."""
        drift = self.process_noise**2 * dt * dt
        self.variance += drift
        g, h = GRAVITY, self.hover_thrust
        slope = -g * thrust / (h * h)
        noise = self.acceleration_variance
        innovation = acceleration - (g * thrust / h - g)
        expected = max(slope * self.variance * slope + noise, noise)
        gain = self.variance * slope / expected
        ratio = innovation * innovation / (self.gate**2 * expected)
        residual = innovation
        if ratio < 1.0:
            self.hover_thrust = float(np.clip(h + gain * innovation, *self.limits))
            self.variance = float(
                np.clip((1.0 - gain * slope) * self.variance, 1e-10, 1.0)
            )
            residual = acceleration - (g * thrust / self.hover_thrust - g)
        elif abs(self._ratio_mean) > 0.2:
            # Everything refused for a while: the hover thrust has jumped.
            self.variance += 1e3 * drift
        signed = np.sign(innovation) * ratio
        a = dt / (1.0 + dt)
        self._residual_mean += a * (residual - self._residual_mean)
        self._ratio_mean += a * (float(np.clip(signed, -1.0, 1.0)) - self._ratio_mean)
        b = dt / (2.0 + dt)
        spread = (residual - self._residual_mean) ** 2 + slope * self.variance * slope
        self.acceleration_variance = float(
            np.clip((1.0 - b) * noise + b * spread, 1.0, 400.0)
        )
        self.innovation_ratio = ratio
        return self.hover_thrust


def hover_range(world: World) -> tuple[float, float] | None:
    """The least and most hover thrust an agent trained in `world` was shown
    (the strongest and the weakest drawn drone's, each with its largest error);
    None when its policy does not see it."""
    error = world.realism.hover_thrust_error
    if error is None:
        return None
    ranges, profile = world.realism.randomization, world.drone.profile
    if ranges is None:
        own = hover_thrust(profile.params)
        return own * (1.0 - error), own * (1.0 + error)
    weakest, strongest = thrust_span(profile, ranges)
    top = profile.gains.velocity.thrust_range[1] * GRAVITY
    return top / strongest * (1.0 - error), top / weakest * (1.0 + error)


def check_hover_thrust(world: World, value: float | None) -> float | None:
    """The hover thrust to give an agent's pilot: None for a policy that does
    not see it; otherwise the value, refused (ValueError) when there is none or
    when no drone the policy was trained for has it: a policy told a number it
    never saw flies as if it knew, and crashes."""
    span = hover_range(world)
    if span is None:
        return None
    if value is None:
        raise ValueError(
            "this policy flies by its drone's hover thrust: measure it with "
            "--hover, then give it with --hover-thrust"
        )
    low, high = span
    if not low <= value <= high:
        raise ValueError(
            f"a hover thrust of {value:.3f} is outside what this policy was trained "
            f"for ({low:.3f} to {high:.3f}): weigh the drone, check its propellers "
            "and its battery"
        )
    return float(value)


@dataclass
class HoverPilot:
    """Flies the hover and measures it (see the module), with what
    `OffboardFlight` asks of a pilot. At the end `status` is "finished" and
    `hover_thrust` the measure (nan otherwise; `reason` says why), and `ending`
    lands the drone.

    course: whose start the drone stands on (its room is watched as in a lap).
    world: the drone, its loops and its PX4's thrust.
    height: of the hover above the floor [m]: above 1 m the ground effect is
        gone, and PX4's own estimator works too (to compare in its log).
    climb: the climb's speed [m/s].
    settle, measure: how long it stands still before it is measured, and how
        long it is measured [s].
    limit: the whole flight's time before it is given up [s].
    """

    world: World
    height: float = 1.5
    climb: float = 0.5
    settle: float = 2.0
    measure: float = 4.0
    limit: float = 25.0
    period: float = 0.02
    safety: Safety = field(default_factory=Safety)
    status: str = field(default="waiting", init=False)
    reason: str = field(default="", init=False)
    ending: str = field(default="", init=False)
    command: Command | None = field(default=None, init=False)
    hover_thrust: float = field(default=np.nan, init=False)
    balance: float = field(default=np.nan, init=False)

    def __post_init__(self) -> None:
        if not 1.0 < self.height:
            raise ValueError("height must be > 1 m: lower, the floor pushes too")
        for name in ("climb", "settle", "measure", "limit", "period"):
            if not getattr(self, name) > 0.0:
                raise ValueError(f"{name} must be > 0")
        course = self.world.course
        if course is None:
            raise ValueError("the hover needs a course: its start and its room")
        self.course: Course = course
        profile = self.world.drone.profile
        params, gains, gear, hitbox = profile
        self.params = params
        self.limits: ActionLimits = autopilot_envelope(params, gains)
        self.referee = course.referee(hitbox.centers, hitbox.radii, gear.points)
        rest = resting_height(gear, params.mass)
        self.start = course.start_state(rest)
        self.target = np.array([*self.start[0:2], -self.height])
        self._check_column()
        self.kp = gains.position.kp
        self.velocity = BatchVelocityController(
            params, gains.velocity, self.period, 1, anti_windup=True
        )
        self.attitude = BatchAttitudeController(gains.attitude)
        self.filter = HoverThrustEstimator(hover_thrust(params))
        self.t0: float | None = None
        self.last_sample: float | None = None
        self.next_action = 0.0
        self.there: float | None = None  # when it reached its height
        self.began: float | None = None  # when the measure began
        self.first = self.latest = 0.0  # the vertical speeds of the measure
        self.push = 0.0  # the integral of the thrust over it [s]
        self.window: tuple[float, float, float] | None = None  # the filter's step

    def _check_column(self) -> None:
        """Nothing within MARGIN of the drone from its start to its height."""
        state = self.start.copy()
        for z in np.arange(self.start[2], -self.height - 1e-9, -0.05):
            state[2] = z
            if np.min(self.referee.monitor.margins(state)[:-1]) < MARGIN:
                raise ValueError(
                    f"no room to hover {self.height:.1f} m above the start: "
                    f"something within {MARGIN:.1f} m at {-z:.1f} m"
                )

    @property
    def done(self) -> bool:
        return self.status not in ("waiting", "flying")

    def update(self, t: float, state: npt.ArrayLike) -> Command | None:
        """One sample, as `Pilot.update`."""
        if self.done:
            return None
        state = np.asarray(state, dtype=float)
        if self.t0 is None:
            self.t0, self.status = t, "flying"
        if self.last_sample is not None and t <= self.last_sample:
            return None
        self._watch(t, state)
        self.last_sample = t
        clock = t - self.t0
        if self.done or self._judge(clock, state):
            return None
        if clock < self.next_action - 1e-9:
            return None
        self.next_action += self.period
        self.command = self._fly(clock, state)
        return self.command

    def _fly(self, clock: float, state: np.ndarray) -> Command:
        """The drone's own loops towards its place above the start."""
        wanted = self.kp * (self.target - state[0:3])
        wanted[2] = np.clip(wanted[2], -self.climb, self.climb)
        yaw = np.array([self.course.start_yaw])
        attitude, thrust = self.velocity.update(wanted[None, :], yaw, state[None, :13])
        rates = self.attitude.update(attitude, state[None, :13])
        action = self.limits.actions(thrust, rates)
        force, turned = self.limits.commands(action)
        return Command(
            time=clock,
            action=action[0],
            force=float(force[0]),
            thrust=float(np.clip(normalized_thrust(force[0], self.params), 0.0, 1.0)),
            rates=turned[0].copy(),
        )

    def _watch(self, t: float, state: np.ndarray) -> None:
        """The thrust that has been pushing since the last sample, and what it
        did to the vertical speed, to the filter and to the balance."""
        if self.command is None or self.there is None or self.last_sample is None:
            return
        dt = t - self.last_sample
        up = -float(state[5])
        # The thrust's vertical part: along the body's z axis, up.
        lift = self.command.thrust * float(quaternion.to_matrix(state[6:10])[2, 2])
        start, push, before = self.window or (self.last_sample, 0.0, self.latest)
        push += lift * dt
        if t - start >= STEP - 1e-9:
            span = t - start
            self.filter.update(span, (up - before) / span, push / span)
            self.window = (t, 0.0, up)
        else:
            self.window = (start, push, before)
        if self.began is not None:
            self.push += lift * dt
        self.latest = up

    def _judge(self, clock: float, state: np.ndarray) -> bool:
        """The hover's stages, and safety; True if the flight ended here."""
        if self.referee.monitor(clock, state):
            kind = self.referee.monitor.collision.kind
            self._end("crashed", KILL, f"touched the {kind}")
            return True
        cos_tilt = 1.0 - 2.0 * (state[7] ** 2 + state[8] ** 2)
        if cos_tilt < np.cos(self.safety.max_tilt):
            self._end("aborted", KILL, "upside down")
            return True
        if clock >= self.limit:
            self._end("timeout", LAND, f"not measured in {self.limit:.0f} s")
            return True
        still = (
            np.linalg.norm(self.target - state[0:3]) < 0.15
            and np.linalg.norm(state[3:6]) < 0.2
        )
        up = -float(state[5])
        if self.there is None:
            if still:
                self.there, self.latest = clock, up
        elif not still:  # disturbed: from the beginning again
            self.there = self.began = self.window = None
        elif self.began is None:
            if clock - self.there >= self.settle:
                self.began, self.first, self.push = clock, up, 0.0
        elif clock - self.began >= self.measure - 1e-9:
            lasted = clock - self.began + (up - self.first) / GRAVITY
            self._measured(self.push / lasted)
            return True
        return False

    def _measured(self, balance: float) -> None:
        self.balance = balance
        estimate = self.filter.hover_thrust
        if abs(estimate / balance - 1.0) > AGREE:
            self._end(
                "aborted", LAND,
                f"the filter ({estimate:.3f}) and the balance ({balance:.3f}) do not "
                "agree: not a steady hover",
            )  # fmt: skip
            return
        self.hover_thrust = balance
        self._end("finished", LAND, f"hover thrust {balance:.3f}")

    def expired(self, now: float) -> bool:
        """As `Pilot.expired`: no samples, the drone lands."""
        if not self.done and self.last_sample is not None:
            silence = now - self.last_sample
            if silence > self.safety.stale_after:
                self._end("aborted", LAND, f"no samples for {silence:.3f} s")
        return self.done

    def abort(self, reason: str, ending: str = LAND) -> None:
        if not self.done:
            self._end("aborted", ending, reason)

    def _end(self, status: str, ending: str, reason: str) -> None:
        self.status, self.ending, self.reason = status, ending, reason


def heavier(world: World, value: float) -> float:
    """The mass [kg] that gives the world's drone this hover thrust: how the
    stand-in plays a weaker or a stronger drone than the profile's (the thrust
    per unit mass is all that a hover, and the policy, can tell)."""
    if not 0.0 < value < 1.0:
        raise ValueError("a hover thrust must be between 0 and 1")
    params = world.drone.profile.params
    return float(thrust_newtons(value, params)) / GRAVITY
