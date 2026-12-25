"""The training environment: n drones flying laps of one course, commanded by a
policy through collective thrust and body rates.

The interface has the shape of Gymnasium's (without depending on it; the adapter
to the library chosen in phase 11 wraps it):

    observation, info = env.reset(seed=0)
    observation, reward, terminated, truncated, info = env.step(action)

with one row per drone: observation (n, size) float32, action (n, 4) in [-1, 1],
reward (n,), terminated and truncated (n,). `observation_space` and
`action_space` describe one row.

Each drone is an episode of its own (a vectorised environment, n copies of one
course flown at once by the batch engine). An episode is one lap: it starts with
the drone standing on the floor at the course's start, its rate pilot landed; it
ends by a crash or the finish (terminated) or the time limit (truncated). A drone
whose episode ends in a step is restarted at once, in that same step: the
observation returned for it is the first of its next episode, and the last one of
the episode that ended is in `info["final_observation"]` (what Gymnasium calls
same-step autoreset; Stable-Baselines3's vectorised environments do the same).

Timing: the physics and the rate loop run at 1 / dt (100 Hz); the policy acts
every `action_repeat` steps (2: 50 Hz), and its action is held in between. The
reward of an environment step is the sum of the rewards of its physics steps.

Realism (`picadero.realism.Realism`, phase 12; all off by default): the motor
lag and the ground effect change the vehicles; with a `randomization` every
drone gets its own numbers each episode (its controller keeps the profile's);
with `sensors` the observation
is built from each drone's onboard estimate (`atalaya.estimator`) instead of
its true state; with a `latency` every command reaches the rate loop that many
physics steps late (a ring of commands on their way, cleared when a drone
restarts). The reward and the referee always judge the true flight. With an
`autopilot` the rate loop is PX4's (phase 14b): the policy's commands go to
PX4's loop, at the same 100 Hz (PX4's own rate barely changes its response:
`jinete.px4`), its gyro noisy with the sensors' noise, its K drawn per drone
with the randomisation. With a `hover_thrust_error` the observation ends with the
drone's hover thrust as measured before the lap (phase 20): `hover_thrust` is
each drone's true one, `measured_hover_thrust` what its policy sees, drawn at
the start of every episode after everything else (so the drones drawn from a
seed at `reset` are the same with it and without it).

`info` (arrays, one entry per drone; meaningful where `done = terminated |
truncated`):
    final_observation (n, size)   the last observation of an episode that ended
    final_state (n, size)         the drones' states at the end of the step (where
                                  an episode ended, before its drone restarted)
    final_clock (n,)              their lap clocks at the end of the step [s]
    crash_time (n,), crash_point (n, 3), crash_check (n,)
                                  where a drone touched something: the moment
                                  [s], its centre of mass then (NED [m]) and the
                                  monitor's check (its `kinds`); nan and -1
                                  where it did not
    status (n,)                   how it ended (codes of escuadron.referee)
    lap_time (n,)                 [s], nan unless it finished
    crossed (n,)                  whether it crossed the last gate (phase 17:
                                  with a stop rule, also a lap that then
                                  crashed or did not stop; without one, the
                                  laps that finished)
    crossing_time (n,)            [s] when it crossed the last gate, nan where
                                  it did not
    episode_return (n,)           the sum of its rewards
    episode_steps (n,)            its number of environment steps
"""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from jineta.atalaya.estimator import BatchEstimator
from jineta.campo.course import Course, check_fit
from jineta.escuadron.contact import BatchGroundContact
from jineta.escuadron.control import BatchRatePilot
from jineta.escuadron.multirotor import BatchMultirotor
from jineta.escuadron.px4 import BatchPX4RatePilot
from jineta.escuadron.referee import CRASHED, FINISHED, FLYING, TIMEOUT, batch_referee
from jineta.escuadron.simulation import BatchFlight
from jineta.jinete.contact import resting_height
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.profiles import MULTIROTOR_PROFILES, MultirotorProfile
from jineta.jinete.proximity import GroundEffect
from jineta.jinete.px4 import hover_thrust
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.realism import Realism
from jineta.picadero.reward import Reward, RewardWeights, episode_end
from jineta.picadero.spaces import (
    ACTION_SIZE,
    ActionLimits,
    BoxSpace,
    autopilot_envelope,
    course_observer,
)


def hover_thrusts(
    params: MultirotorParams, values: dict[str, np.ndarray]
) -> np.ndarray:
    """The hover thrusts (k,) of k drawn drones (`Randomization.draw`'s values
    around `params`): the profile's, times each drone's mass and over its
    thrust (coefficient x speed^2) relative to the profile's."""
    thrust = (values["thrust_coefficient"] / params.thrust_coefficient) * (
        values["max_rotor_speed"] / params.max_rotor_speed
    ) ** 2
    return hover_thrust(params) * (values["mass"] / params.mass) / thrust


@dataclass
class CourseEnv:
    """n drones of one profile learning one course.

    course: the course (room, gates, obstacles, start, time limit).
    n: number of drones (episodes flown at once).
    profile: the vehicle (parameters, gains, landing gear, hitbox).
    limits: the action envelope; by default the profile's autopilot envelope.
    weights: the reward weights.
    dt: the step of the physics and the rate loop [s].
    action_repeat: physics steps per action (the policy acts every
        action_repeat * dt seconds).
    lookahead: gates ahead in the observation.
    nearest: surfaces around the drone in the observation (0: none; walls,
        floor, ceiling, obstacles and gate frames, see spaces.Surroundings).
    margin: added to the radius of every sphere of the hitbox [m]: coming that
        close to a wall, the ceiling, an obstacle or a frame is a crash (a safety
        margin the policy learns to keep; the floor is still judged by the
        landing gear).
    realism: the effects of a real flight that are simulated (`Realism`; none
        by default).
    stop: with a `StopAfterFinish`, the episode goes on past the last gate
        until the drone is stopped and level (`picadero.finish`); the
        observation gets one more number, 1 after the last gate.
    """

    course: Course
    n: int = 1
    profile: MultirotorProfile = MULTIROTOR_PROFILES["iris"]
    limits: ActionLimits | None = None
    weights: RewardWeights = field(default_factory=RewardWeights)
    dt: float = 0.01
    action_repeat: int = 2
    lookahead: int = 2
    nearest: int = 0
    margin: float = 0.0
    realism: Realism = field(default_factory=Realism)
    stop: StopAfterFinish | None = None
    np_random: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError("n (number of drones) must be >= 1")
        if self.action_repeat < 1:
            raise ValueError("action_repeat must be >= 1")
        if not self.dt > 0.0:
            raise ValueError("dt must be > 0")
        if not self.margin >= 0.0:
            raise ValueError("margin must be >= 0")
        params, gains, gear, hitbox = self.profile
        if self.limits is None:
            self.limits = autopilot_envelope(params, gains)
        self.observer = course_observer(
            self.course,
            self.lookahead,
            self.nearest,
            self.stop is not None,
            self.realism.hover_thrust_error is not None,
        )
        self.reward = Reward(self.course.gates, self.weights, self.dt)
        self.vehicles = BatchMultirotor(
            params,
            self.n,
            contact=BatchGroundContact(gear),
            motor_lag=self.realism.motor_lag,
            ground_effect=GroundEffect() if self.realism.ground_effect else None,
        )
        # A drone that cannot stand on the start or fit through a gate (with
        # the margin) could never fly the lap: refused (phase 15).
        rest = resting_height(gear, params.mass)
        check_fit(self.course, hitbox.centers, hitbox.radii + self.margin, rest)
        referee = batch_referee(
            self.course, hitbox.centers, hitbox.radii + self.margin, gear.points, self.n
        )
        self.start = self.vehicles.initial_state(
            self.course.start_state(resting_height(gear, params.mass))
        )
        self.start.flags.writeable = False
        self.flight = BatchFlight(
            self.vehicles, referee, self.dt, np.tile(self.start, (self.n, 1))
        )
        self.pilot: BatchRatePilot | BatchPX4RatePilot
        if self.realism.autopilot is None:
            self.pilot = BatchRatePilot(self.vehicles, gains.rate, self.dt, landed=True)
        else:
            sensors = self.realism.sensors
            noise = 0.0 if sensors is None else sensors.gyro_noise_density
            self.pilot = BatchPX4RatePilot(
                self.vehicles,
                self.realism.autopilot,
                self.dt,
                landed=True,
                gyro_noise=noise / np.sqrt(self.dt),
            )
        self.estimator = None
        if self.realism.sensors is not None:
            self.estimator = BatchEstimator(self.realism.sensors, self.n, self.dt)
        # Every drone's hover thrust, and what was measured of it (phase 20).
        self.hover_thrust = np.full(self.n, hover_thrust(params))
        self.measured_hover_thrust = self.hover_thrust.copy()
        # Commands on their way to the rate loop (latency): a ring with a slot
        # for each of the last `ring` physics steps; drone i's command arrives
        # delays[i] steps after it was sent.
        longest = self.realism.max_latency_steps(self.dt)
        self.ring = longest + 1 if longest > 0 else 0
        self.delays = np.full(self.n, self.realism.latency_steps(self.dt))
        self.pending_thrust = np.zeros((self.ring, self.n))
        self.pending_rates = np.zeros((self.ring, self.n, 3))
        self.physics_steps = 0
        # After the finish (with `stop`): which drones are stopping, and how
        # that ended (FLYING while it goes on; FINISHED, CRASHED or TIMEOUT).
        self.stopping = np.zeros(self.n, dtype=bool)
        self.outcome = np.full(self.n, FLYING)
        self.previous_action = np.zeros((self.n, ACTION_SIZE))
        self.episode_return = np.zeros(self.n)
        self.episode_steps = np.zeros(self.n, dtype=int)
        self._use_generator(np.random.default_rng())

    def _use_generator(self, rng: np.random.Generator) -> None:
        """Draw everything (sensors, randomisation, PX4's gyro) from `rng`."""
        self.np_random = rng
        if isinstance(self.pilot, BatchPX4RatePilot):
            self.pilot.rng = rng

    @property
    def observation_space(self) -> BoxSpace:
        return self.observer.space

    @property
    def action_space(self) -> BoxSpace:
        return self.limits.space

    @property
    def step_time(self) -> float:
        """Time between two actions [s]."""
        return self.action_repeat * self.dt

    def reset(
        self, seed: int | None = None, options: dict | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode for every drone; returns the observations (n, size)
        and an empty info. `seed` seeds `np_random`, which draws the sensors'
        noise (and the randomisation of phase 12)."""
        if seed is not None:
            self._use_generator(np.random.default_rng(seed))
        self._restart(np.ones(self.n, dtype=bool))
        return self._observe(), {}

    def step(
        self, action: npt.ArrayLike
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Fly every drone for one action; returns observations (n, size),
        rewards (n,), terminated (n,), truncated (n,) and info (see the module)."""
        action = np.asarray(action, dtype=float)
        if action.shape != (self.n, ACTION_SIZE):
            raise ValueError(f"action must have shape ({self.n}, {ACTION_SIZE})")
        action = np.clip(action, -1.0, 1.0)
        thrust, rates = self.limits.commands(action)
        referee = self.flight.referee
        reward = np.zeros(self.n)
        weights = self.reward.weights
        for _ in range(self.action_repeat):
            active = ~referee.ended
            coasting = self.stopping & (self.outcome == FLYING)
            if not np.any(active | coasting):
                break
            if self.ring == 0:
                self.pilot.thrust_command, self.pilot.rate_command = thrust, rates
            else:  # the command sent `delays` physics steps ago arrives now
                slot = self.physics_steps % self.ring
                self.pending_thrust[slot] = thrust
                self.pending_rates[slot] = rates
                arriving = (self.physics_steps - self.delays) % self.ring
                drones = np.arange(self.n)
                self.pilot.thrust_command = self.pending_thrust[arriving, drones]
                self.pilot.rate_command = self.pending_rates[arriving, drones]
            self.physics_steps += 1
            target, passed = referee.next_gate.copy(), referee.passed.copy()
            previous = self.flight.states.copy()
            if self.stop is None:
                self.flight.step(self.pilot)
            else:  # the drones stopping after the finish fly on
                self.flight.step(self.pilot, coasting)
            if self.estimator is not None:
                self.estimator.step(previous, self.flight.states, self.np_random)
            crashed = active & (referee.status == CRASHED)
            reward += self.reward(
                previous[:, 0:3],
                self.flight.states[:, 0:3],
                target,
                referee.passed - passed,
                crashed,
                active,
            )
            if self.stop is not None:
                reward += self._after_finish(active, coasting, weights, previous)
        self.previous_action = action
        self.episode_return += reward
        self.episode_steps += 1

        status = referee.status.copy()
        lap_time = referee.lap_time
        crossed = status == FINISHED  # the referee's finish: the last gate
        crossing_time = np.where(crossed, referee.end_time, np.nan)
        if self.stop is not None:  # a finish counts once the drone has stopped
            status = np.where(status == FINISHED, self.outcome, status)
            lap_time = np.where(status == FINISHED, referee.end_time, np.nan)
        terminated, truncated = episode_end(status)
        done = terminated | truncated
        monitor = referee.monitor
        info: dict[str, Any] = {
            "final_observation": self._observe(),
            "final_state": self.flight.states.copy(),
            "final_clock": self.flight.clock.copy(),
            "crash_time": monitor.time.copy(),
            "crash_point": monitor.position.copy(),
            "crash_check": monitor.check.copy(),
            "status": status,
            "lap_time": lap_time,
            "crossed": crossed,
            "crossing_time": crossing_time,
            "episode_return": self.episode_return.copy(),
            "episode_steps": self.episode_steps.copy(),
        }
        if np.any(done):
            self._restart(done)
        return self._observe(), reward, terminated, truncated, info

    def _after_finish(
        self,
        active: np.ndarray,
        coasting: np.ndarray,
        weights: RewardWeights,
        previous: np.ndarray,
    ) -> np.ndarray:
        """One physics step after the finish: the drones that have just crossed
        the last gate start stopping; the ones that were stopping are checked
        for a collision (a crash), for being stopped (a finish) and against the
        window (a time-out). Returns their reward of the step (n,)."""
        referee, stop = self.flight.referee, self.stop
        self.stopping |= active & (referee.status == FINISHED)
        reward = np.zeros(self.n)
        if not np.any(coasting):
            return reward
        states, clock = self.flight.states, self.flight.clock
        hit = referee.monitor(clock, states, coasting) & coasting
        stopped = coasting & ~hit & stop.stopped(states)
        late = (
            coasting
            & ~hit
            & ~stopped
            & (clock - referee.end_time >= stop.window - 1e-9)
        )
        self.outcome[hit] = CRASHED
        self.outcome[stopped] = FINISHED
        self.outcome[late] = TIMEOUT
        moved = states[:, 0:3] - previous[:, 0:3]
        flown = np.sqrt(np.sum(moved * moved, axis=1))
        return (
            np.where(coasting, -weights.time * self.dt - weights.overrun * flown, 0.0)
            - weights.crash * hit
            + weights.stop * stopped
        )

    def close(self) -> None:
        """Nothing to release (Gymnasium's interface has it; `ParallelEnv`
        stops its workers)."""

    def _restart(self, drones: np.ndarray) -> None:
        """These drones (a mask) start a new lap: standing on the floor at the
        start, pilot landed with a clean loop, no previous action."""
        self.flight.reset(drones, self.start)
        self.pilot.reset(drones)
        self.pilot.landed[drones] = True
        self.stopping[drones] = False
        self.outcome[drones] = FLYING
        randomization = self.realism.randomization
        if randomization is not None:
            values, latency = randomization.draw(
                self.vehicles.params, self.np_random, int(np.sum(drones))
            )
            self.vehicles.set_parameters(drones, **values)
            self.delays[drones] = np.round(latency / self.dt).astype(int)
            self.hover_thrust[drones] = hover_thrusts(self.vehicles.params, values)
            if isinstance(self.pilot, BatchPX4RatePilot):
                self.pilot.rate_loop.k_factor[drones] = randomization.draw_rate_loop(
                    self.np_random, int(np.sum(drones))
                )
        self.pending_thrust[:, drones] = 0.0
        self.pending_rates[:, drones] = 0.0
        if self.estimator is not None:
            self.estimator.reset(drones, self.start, self.np_random)
        error = self.realism.hover_thrust_error
        if error is not None:
            drawn = 0.0
            if error > 0.0:
                drawn = self.np_random.uniform(-error, error, int(np.sum(drones)))
            self.measured_hover_thrust[drones] = self.hover_thrust[drones] * (
                1.0 + drawn
            )
        self.previous_action[drones] = 0.0
        self.episode_return[drones] = 0.0
        self.episode_steps[drones] = 0

    def _observe(self) -> np.ndarray:
        """What the policy sees: built from the true states, or from the
        estimated ones with sensors."""
        states = (
            self.flight.states if self.estimator is None else self.estimator.estimate
        )
        observation = self.observer(
            states,
            self.flight.referee.next_gate,
            self.previous_action,
            self.measured_hover_thrust,
        )
        return observation.astype(np.float32)
