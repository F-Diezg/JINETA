"""The pilot: a trained policy flying one drone from a stream of state samples.

In training, `CourseEnv` flies the drones and knows everything. On a real drone
(or against PX4 in software-in-the-loop) the policy only gets what the
autopilot estimates, sample after sample, and its commands go to the autopilot.
`Pilot` is that loop without any network: it is handed samples (a time and a
state in the rigid body's layout, NED) and answers with commands; whoever
talks to the autopilot (MAVLink, phase 14 step 4) passes them on.

For every sample, in this order:
  1. the lap: the course's referee (`campo.referee.Referee`, with the drone's
     hitbox) judges the sample as it judges a simulated flight: the next gate,
     the gates crossed in order, a touch of a wall, the ceiling, an obstacle, a
     frame or the floor after take-off, and the time limit. The room exists
     only here: on a real drone a "crash" is the hitbox reaching a surface in
     the estimate, and the flight is stopped at that moment;
  2. safety: a drone tilted beyond `Safety.max_tilt` (losing control: upside
     down) is aborted; so is one whose samples stop arriving
     (`Pilot.expired(now)`, checked with the caller's clock);
  3. the policy: every `period` (0.02 s, 50 Hz, as in training) the observation
     is built from this sample as the environment builds it
     (`riendas.observation`), the agent's mean action is turned into a
     collective thrust [N] and body rates [rad/s] by the training's envelope
     (`ActionLimits`), and the thrust into PX4's normalised thrust
     (`jinete.px4`). Between two actions the last command holds, as in
     training.

The lap clock starts at the first sample (`t0`): the drone standing on the
floor at the course's start. An agent trained with the stop after the finish
(its info's "stop") keeps flying after the last gate, seeing the finish flag,
until it has stopped (`StopAfterFinish`: a finish), touches something (a
crash) or the window passes (a time-out), as the environment judges it; its
lap time is still the crossing of the last gate. Other agents end at the last
gate.

When the lap ends, `ending` says what the autopilot should do: "hold" (stop
and hover in place: the lap finished or its time ran out), "kill" (stop the
motors: the hitbox touched something, or the drone is upside down), or "land"
(the samples stopped arriving: the pilot no longer knows where the drone is).
What each means on PX4 is the transport's business (step 4).

A policy that flies by its drone's hover thrust (phase 20) is given the one
measured before the lap (`hover_thrust`, `riendas.hover`), the same all along the
lap as in training; without it the pilot refuses to fly it.

`lap()` gives the flight as a recording's lap (the samples the policy acted
on, and the one that ended the lap), so `tribuna` can show it.
"""

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from jineta.campo.course import Course
from jineta.campo.referee import Referee
from jineta.doma.policy import Agent
from jineta.jinete.contact import resting_height
from jineta.jinete.profiles import MULTIROTOR_PROFILES, MultirotorProfile
from jineta.jinete.px4 import normalized_thrust
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.recording import Lap
from jineta.picadero.spaces import ACTION_SIZE, ActionLimits, autopilot_envelope
from riendas.observation import DEFAULT_LOOKAHEAD, observe, observer_for

# Ends of a lap and what the autopilot should do then.
HOLD, KILL, LAND = "hold", "kill", "land"


@dataclass(frozen=True)
class Safety:
    """When the pilot gives up a flight.

    max_tilt: [rad] between the body's z axis and the vertical. Phase 11's
        lap reaches 84.5 deg (measured), so a racing policy needs a wide
        limit; beyond 110 deg the drone is upside down.
    stale_after: [s] without a sample before the pilot stops trusting what
        it knows (at 50 Hz, five samples missed).
    """

    max_tilt: float = float(np.radians(110.0))
    stale_after: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 < self.max_tilt <= np.pi:
            raise ValueError("max_tilt must be in (0, pi]")
        if not self.stale_after > 0.0:
            raise ValueError("stale_after must be > 0")


@dataclass(frozen=True)
class Command:
    """What the pilot asks of the autopilot, answering the sample at `time`
    (lap clock [s]): the policy's action (4,), the collective thrust [N] and
    PX4's normalised thrust (clipped to [0, 1]), the body rates [rad/s] FRD."""

    time: float
    action: np.ndarray
    force: float
    thrust: float
    rates: np.ndarray


@dataclass
class Pilot:
    """A trained agent flying a lap of `course` from state samples (see the
    module). `profile` is the vehicle the agent was trained on (its envelope,
    hitbox and landing gear judge the lap; its rotors give the normalised
    thrust); `limits` the action envelope (by default the profile's
    autopilot's, as in training); `period` the policy's step [s]; `margin` is
    added to the hitbox's spheres for the referee (0, as when a policy is
    measured)."""

    agent: Agent
    course: Course
    profile: MultirotorProfile = MULTIROTOR_PROFILES["iris"]
    limits: ActionLimits | None = None
    period: float = 0.02
    safety: Safety = field(default_factory=Safety)
    stop: StopAfterFinish = field(default_factory=StopAfterFinish)
    margin: float = 0.0
    lookahead: int = DEFAULT_LOOKAHEAD
    hover_thrust: float | None = None
    status: str = field(default="waiting", init=False)
    reason: str = field(default="", init=False)
    ending: str = field(default="", init=False)
    command: Command | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if not self.period > 0.0:
            raise ValueError("period must be > 0")
        if not self.margin >= 0.0:
            raise ValueError("margin must be >= 0")
        params, gains, gear, hitbox = self.profile
        if self.limits is None:
            self.limits = autopilot_envelope(params, gains)
        self.observer = observer_for(self.course, self.agent, self.lookahead)
        self.stops = self.observer.finish_flag
        if self.observer.hover_thrust and self.hover_thrust is None:
            raise ValueError(
                "this policy flies by its drone's hover thrust: measure it first "
                "(riendas.hover)"
            )
        self.referee: Referee = self.course.referee(
            hitbox.centers, hitbox.radii + self.margin, gear.points
        )
        # Where the lap starts: standing on the floor at the course's start.
        self.start = self.course.start_state(resting_height(gear, params.mass))
        self.t0: float | None = None
        self.last_sample: float | None = None
        self.next_action = 0.0
        self.previous_action = np.zeros(ACTION_SIZE)
        self.clearance = np.inf
        self.lap_time = np.nan
        self.crash_time = np.nan
        self.crash_point = np.full(3, np.nan)
        self.crash_kind = ""
        self.times: list[float] = []
        self.states: list[np.ndarray] = []

    @property
    def done(self) -> bool:
        """True once the lap has ended (or the flight was aborted)."""
        return self.status not in ("waiting", "flying", "stopping")

    @property
    def next_gate(self) -> int:
        """The gate the policy is flying to (-1 after the last one)."""
        gate = self.referee.next_gate
        return -1 if gate is None else gate

    def update(self, t: float, state: npt.ArrayLike) -> Command | None:
        """Take one sample (its time [s] on any clock, its state: at least the
        rigid body's 13 numbers). Returns a new command when the policy acts on
        this sample; None otherwise (the last command holds, or the lap has
        ended: see `done`)."""
        if self.done:
            return None
        state = np.asarray(state, dtype=float)
        if self.t0 is None:
            self.t0 = t
            self.status = "flying"
        if self.last_sample is not None and t <= self.last_sample:
            return None  # an old sample, or one already seen
        self.last_sample = t
        clock = t - self.t0
        if self._judge(clock, state):
            self._record(clock, state)
            return None
        if clock < self.next_action - 1e-9:
            return None
        self.next_action += self.period
        if self.times:  # as `fly` measures it: after every step, not the start
            margins = self.referee.monitor.margins(state)[:-1]
            self.clearance = min(self.clearance, float(np.min(margins)))
        self._record(clock, state)
        observation = observe(
            self.observer,
            state,
            self.next_gate,
            self.previous_action,
            self.hover_thrust,
        )
        action = self.agent.act(observation[None, :])[0]
        action = np.clip(action, -1.0, 1.0)
        force, rates = self.limits.commands(action[None, :])
        self.previous_action = action
        self.command = Command(
            time=clock,
            action=action,
            force=float(force[0]),
            thrust=float(
                np.clip(normalized_thrust(force[0], self.profile.params), 0.0, 1.0)
            ),
            rates=rates[0].copy(),
        )
        return self.command

    def expired(self, now: float) -> bool:
        """Check the samples are still arriving at `now` (the samples' clock
        [s]); when they are not, the flight is aborted ("land"). True if the
        pilot has given up."""
        if self.done:
            return True
        if self.last_sample is not None and (
            now - self.last_sample > self.safety.stale_after
        ):
            silence = now - self.last_sample
            self._end("aborted", LAND, f"no samples for {silence:.3f} s")
            return True
        return False

    def abort(self, reason: str, ending: str = LAND) -> None:
        """Give up the flight from outside (the operator, the link)."""
        if not self.done:
            self._end("aborted", ending, reason)

    def _judge(self, clock: float, state: np.ndarray) -> bool:
        """The lap and safety for one sample; True if the flight ended here."""
        referee = self.referee
        if self.status == "flying":
            referee(clock, state)
            if referee.status == "finished":
                self.lap_time = float(referee.end_time)
                if not self.stops:
                    self._end("finished", HOLD, "the last gate")
                    return True
                self.status = "stopping"
            elif referee.status == "crashed":
                self._crash(referee.monitor.collision)
                return True
            elif referee.status == "timeout":
                self._end("timeout", HOLD, "the time limit")
                return True
        elif self.status == "stopping":
            if referee.monitor(clock, state):
                self._crash(referee.monitor.collision)
                return True
            if self.stop.stopped(state[None, :13])[0]:
                self._end("finished", HOLD, "stopped after the last gate")
                return True
            if clock - referee.end_time >= self.stop.window - 1e-9:
                self._end("timeout", HOLD, "not stopped after the last gate")
                return True
        cos_tilt = 1.0 - 2.0 * (state[7] ** 2 + state[8] ** 2)
        if cos_tilt < np.cos(self.safety.max_tilt):
            tilt = np.degrees(np.arccos(np.clip(cos_tilt, -1.0, 1.0)))
            self._end("aborted", KILL, f"tilted {tilt:.0f} deg")
            return True
        return False

    def _crash(self, collision) -> None:
        self.crash_time = float(collision.time)
        self.crash_point = np.array(collision.position, dtype=float)
        self.crash_kind = collision.kind
        self.lap_time = np.nan
        self._end("crashed", KILL, f"touched the {collision.kind}")

    def _end(self, status: str, ending: str, reason: str) -> None:
        self.status, self.ending, self.reason = status, ending, reason
        if status != "finished":
            self.lap_time = np.nan

    def _record(self, clock: float, state: np.ndarray) -> None:
        self.times.append(clock)
        self.states.append(state[:13].copy())

    def lap(self, label: str = "pilot") -> Lap:
        """The flight as a recording's lap: the samples the policy acted on
        and the one that ended the lap. A recording knows three endings; a
        flight aborted, or not ended yet, is recorded as "timeout" (it did not
        finish and touched nothing; `reason` says why it stopped)."""
        if not self.times:
            raise ValueError("nothing flown yet")
        status = self.status
        if status not in ("finished", "crashed", "timeout"):
            status = "timeout"
        gates = len(self.referee.passes)
        pass_times = np.full(len(self.course.gates), np.nan)
        for gate_pass in self.referee.passes:
            pass_times[gate_pass.gate] = gate_pass.time
        states = np.array(self.states)
        return Lap(
            course=0,
            label=label,
            status=status,
            lap_time=self.lap_time if status == "finished" else np.nan,
            gates=gates,
            pass_times=pass_times,
            clearance=self.clearance if np.isfinite(self.clearance) else np.nan,
            crash_time=self.crash_time,
            crash_point=self.crash_point,
            crash_kind=self.crash_kind,
            times=np.array(self.times),
            positions=states[:, 0:3],
            attitudes=states[:, 6:10],
        )
