"""The automatic teacher (phase 16, part three): a drone flown along its
schedule with its own loops.

Given a `CourseEnv` (its course, its drone's profile, its realism), the
teacher plans the path (`plan.plan_path`), times it for the weakest drone the
realism draws (`schedule.Budget`, `schedule.Schedule`) and flies every drone
of the environment along it through the environment's own interface, as a
policy does: it reads the state a policy would see (the onboard estimate) and
gives collective thrust and body rates.

It follows the path, not a clock. Every drone keeps its progress, the
closest point of the path's table to it, searched a metre ahead of where it
was and never going back (as the path follower of phase 10). There it reads
the path's point p, its tangent t and the schedule's speed v, and flies the
cascade PX4 flies (its position controller, `mc_pos_control`):
  - position: a velocity command v t + Kp (p - x), the path's velocity with
    the drone's position loop pulling it back onto the path (Kp: the drone
    file's `gains.position`, PX4's MPC_XY_P and MPC_Z_P by default);
  - velocity: the drone file's velocity loop (PI, its tilt and thrust
    limits, PX4's anti-windup), with the schedule's acceleration added
    (feed-forward, PX4's acceleration setpoint): the turn's v^2 k and the
    speeding up, plus the drag;
  - attitude: the drone file's attitude loop gives the body rates.
Its command depends on the drone's state alone, as the policy that copies it
(which has no clock); a drone that falls behind is not chased by a reference
running away.

Nothing in it is tuned: every number comes from the drone's profile and the
realism's ranges.
  - The feed-forward is read ahead in the schedule's time by the lag of the
    drone's attitude, the time constant of its attitude loop (1 / kp, roll):
    the tilt it asks for arrives about that much later. (With the ranges'
    mean latency added, 0.217 s instead of 0.2 for the Iris's gains, fewer
    drawn Iris finished the first course: 53 of 64 against 62.) Its drag
    part is the drag at the schedule's speed there, not at the drone's: at
    its own speed a drone too fast would be pushed faster.
  - At the start the schedule is at rest, where following the path gives no
    speed to follow: a drone too weak for its feed-forward alone would sit
    on the floor for ever (seen: a drawn X500 with 79 % of the profile's
    thrust). Until the schedule's first lag time, the speed asked for is the
    schedule's at that time.
  - The thrust is asked for the drawn drones on average: a command's thrust
    is the profile's; the drawn drone gives its thrust factor (thrust
    coefficient x rotor speed squared) times it and carries its mass factor,
    so the loop's mass is the profile's times E[mass] / E[thrust] over the
    ranges (the integral of the velocity loop takes up the rest).
  - The drag is the profile's model with its factors' means: the rotors'
    on the part of the velocity in their plane (tilted, it pushes up or
    down too), the body's along the velocity.
  - The nose points along the path (the heading of its tangent where it is
    not steep; the first such heading on the climb from the start).

Each drone at its own pace (phase 20). When the environment shows the drones'
hover thrust (`Realism.hover_thrust_error`), the teacher times the path for each
drone (`schedule.ScheduleFamily`) and asks for its own thrust, both from the
measured number and not from the true one: a teacher should know no more than its
student sees, or two drones that look the same to the policy would be flown
differently and it could only learn something between the two. With h the hover
thrust, the drone's largest thrust per unit mass is high g / h (high: the top of
the thrust range); its schedule is the one for all of it but the reserve
(`schedule.RESERVE`), and the mass its loops work with is the one the profile's
rotors would hold up at h, never more than the drawn drones' on average: a drone
weaker than the average flies as before phase 20, a little behind its schedule.
(Asked for all it needs it keeps up with a schedule that leaves it no reserve:
of the weakest eighth of 1024 drawn X500s 59 % finished against 75 %.)

After the finish such a drone never speeds up again: slower than its schedule
there, it brakes from the speed it has to the same place of rest, at the
schedule's braking times (v / v_schedule)^2 (v^2 = 2 a d). Without it, a drone
that braked early found itself short of the end with a schedule still moving,
sped up again and hit the wall behind the last gate.

After the finish it also corrects its attitude more gently, with `STOPPING` of the
drone's attitude gain in roll and pitch (phase 22c). A drone whose drawn motors are
slow answers late: levelling off at the gain that follows a path it overshoots, tilts
the other way and never stops (the 10 inch with motors 1.9 times slower than its file's:
still swinging to 30 degrees 3 s after the finish). Before the finish the gain stays:
with less of it in the whole flight the drones stop too, but follow the path worse and
hit gates (the 15 inch, on 12 random courses: 82 % of the drawn ones finish against
88 %). After it there is nothing left to follow.
"""

import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from jineta.campo.course import Course
from jineta.core.environment import GRAVITY
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.escuadron import quaternion
from jineta.escuadron.control import BatchAttitudeController, BatchVelocityController
from jineta.jinete.px4 import thrust_newtons
from jineta.picadero.drone import Drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.imitation import imitate
from jineta.picadero.plan import plan_path
from jineta.picadero.randomization import NONE, Randomization
from jineta.picadero.realism import RANDOMISED_PX4_LAB, Realism
from jineta.picadero.schedule import (
    RESERVE,
    Budget,
    Schedule,
    ScheduleFamily,
    scheduled_thrust,
    teacher_family,
    teacher_schedule,
)
from jineta.picadero.training import TRAINING_MARGIN, TRAINING_WEIGHTS, train
from jineta.picadero.world import realism_for

WINDOW = 1.0  # m of path searched ahead for a drone's progress
STEEP = 0.5  # a tangent with less horizontal part than this sets no heading
# Of the attitude gain, roll and pitch, after the finish. Not a fine choice: from 1/2 to
# 3/4 of it no 10 inch keeps moving on the first course.
STOPPING = 2.0 / 3.0
APART = 1e4  # s between two drones' clocks laid one after the other (`_Paces`)


def _mean(ranges: Randomization, name: str) -> float:
    """The mean of a range's factor (uniform, or uniform in its logarithm)."""
    low, high = getattr(ranges, name)
    if high == low:
        return low
    if name in ranges.LOG:
        return (high - low) / math.log(high / low)
    return 0.5 * (low + high)


def thrust_per_mass(ranges: Randomization) -> float:
    """The drawn drones' thrust per unit mass for a given command, over the
    profile's, on average: E[thrust coefficient] E[rotor speed^2] /
    E[mass] (rotor speed uniform in [a, b]: E = (a^2 + a b + b^2) / 3)."""
    a, b = ranges.max_rotor_speed
    return (
        _mean(ranges, "thrust_coefficient")
        * (a * a + a * b + b * b)
        / 3.0
        / _mean(ranges, "mass")
    )


def headings(tangents: np.ndarray, start_yaw: float) -> np.ndarray:
    """The nose's heading along a path [rad] (unwrapped): its tangent's where
    the tangent's horizontal part is at least `STEEP`, the nearest such one
    before it elsewhere (the first one on the climb from the start; the
    start's heading if there is none)."""
    horizontal = np.linalg.norm(tangents[:, :2], axis=1)
    flat = horizontal >= STEEP
    if not np.any(flat):
        return np.full(len(tangents), start_yaw)
    yaw = np.arctan2(tangents[:, 1], tangents[:, 0])
    index = np.where(flat, np.arange(len(tangents)), 0)
    index = np.maximum.accumulate(index)
    first = int(np.argmax(flat))
    index[:first] = first
    return np.unwrap(yaw[index])


class _Paces:
    """The schedules of n drones, each its own (phase 20), read at the drones'
    places on the path; a drone gets a new one when it restarts."""

    def __init__(self, family: ScheduleFamily, n: int, lead: float) -> None:
        path = family.plan.path
        self.family, self.lead = family, lead
        self.tangents, self.curvatures = path.tangents, path.curvatures
        self.points = len(path.s)
        self.squared = np.zeros((n, self.points))
        self.along = np.zeros((n, self.points))
        # Every drone's clock along the path, one drone's after another's
        # (`APART` between them), so one search finds all of them.
        self.clock = np.zeros((n, self.points))
        self.kick = np.zeros(n, dtype=int)

    def assign(self, drones: np.ndarray, thrust: np.ndarray) -> None:
        """Time these drones (a mask) for these thrusts per unit mass [m/s^2]."""
        rows = np.flatnonzero(drones)
        timed = self.family.mix(thrust)
        self.squared[rows], self.along[rows] = timed.squared, timed.along
        self.clock[rows] = timed.time + APART * rows[:, None]
        self.kick[rows] = np.sum(timed.time < self.lead, axis=1)

    def speed(self, i: np.ndarray) -> np.ndarray:
        """Every drone's scheduled speed at its point i (n,) [m/s]."""
        return np.sqrt(self.squared[np.arange(len(i)), i])

    def ahead(self, i: np.ndarray) -> np.ndarray:
        """The points the drones are due at a lead after their points i (n,)."""
        rows = np.arange(len(i))
        due = np.searchsorted(self.clock.ravel(), self.clock[rows, i] + self.lead)
        return np.minimum(due - rows * self.points, self.points - 1)

    def acceleration(self, i: np.ndarray) -> np.ndarray:
        """Their scheduled accelerations at the points i (n, 3) NED [m/s^2]."""
        rows = np.arange(len(i))
        return (
            self.along[rows, i][:, None] * self.tangents[i]
            + self.squared[rows, i][:, None] * self.curvatures[i]
        )


class AutoTeacher:
    """The automatic teacher flying a `CourseEnv` (see the module). A drone
    whose episode has just restarted (`episode_steps` 0) starts its progress
    and its loops again. `ranges` are what it knows of the drones it flies
    (the environment's draws by default), `schedule` is planned for them
    unless given. Where the environment shows the drones' hover thrust, every
    drone flies its own schedule, `reserve` of its thrust left to correct with,
    unless one `schedule` is given for all; `schedule` is then the weakest's."""

    def __init__(
        self,
        env: CourseEnv,
        schedule: Schedule | None = None,
        ranges: Randomization | None = None,
        reserve: float = RESERVE,
    ) -> None:
        if ranges is None:
            ranges = env.realism.randomization or NONE
        self.knows_thrust = env.realism.hover_thrust_error is not None
        family = None
        if schedule is None:
            plan = plan_path(env.course, env.profile)
            if self.knows_thrust:
                family = teacher_family(plan, env.profile, ranges, reserve)
                schedule = family.schedules[0]
            else:
                schedule = teacher_schedule(plan, Budget.drawn(env.profile, ranges))
        self.env = env
        self.schedule = schedule
        params, gains, _, _ = env.profile
        path = schedule.plan.path
        self.points = path.points
        self.tangents = path.tangents
        self.yaw = headings(path.tangents, env.course.start_yaw)
        self.kp = gains.position.kp
        self.velocity = BatchVelocityController(
            replace(params, mass=params.mass / thrust_per_mass(ranges)),
            gains.velocity,
            env.step_time,
            env.n,
            anti_windup=True,
        )
        self.attitude = BatchAttitudeController(gains.attitude)
        # The teacher that knows no thrust is kept as it was before phase 20.
        softer = STOPPING if self.knows_thrust else 1.0
        self.stopping = BatchAttitudeController(
            replace(gains.attitude, kp=gains.attitude.kp * [softer, softer, 1.0])
        )
        self.lead = 1.0 / float(gains.attitude.kp[0])
        self.kick = int(np.searchsorted(schedule.time, self.lead))
        self.reserve = reserve
        self.paces = None if family is None else _Paces(family, env.n, self.lead)
        self.finish = int(np.searchsorted(path.s, schedule.plan.finish_s))
        # The drag along the velocity at speed v, d(v) = rotor v + body v^2,
        # for the profile's numbers times their mean factors.
        rotors = len(params.rotors)
        hover = math.sqrt(params.mass * GRAVITY / (rotors * params.thrust_coefficient))
        mass = params.mass * _mean(ranges, "mass")
        self.rotor_drag = (
            rotors * params.rotor_drag_coefficient * hover * _mean(ranges, "rotor_drag")
        ) / mass
        self.body_drag = (
            0.5
            * params.reference_density
            * float(np.mean(params.body_drag_area))
            * _mean(ranges, "body_drag")
            / mass
        )
        self.spacing = float(path.s[1])
        self.window = int(np.ceil(WINDOW / self.spacing))
        self.progress = np.zeros(env.n, dtype=int)

    def commands(self, states: np.ndarray) -> tuple[np.ndarray, ...]:
        """The velocity commands (n, 3), headings (n,) and feed-forward
        accelerations (n, 3) for the drones' states, their progress updated."""
        last = len(self.points) - 1
        ahead = np.minimum(self.progress[:, None] + np.arange(self.window), last)
        gaps = self.points[ahead] - states[:, None, 0:3]
        nearest = np.argmin(np.einsum("nwk,nwk->nw", gaps, gaps), axis=1)
        self.progress = ahead[np.arange(len(states)), nearest]
        i = self.progress
        schedule, paces = self.schedule, self.paces
        if paces is None:
            flying = schedule.speed[np.maximum(i, self.kick)]
        else:
            flying = paces.speed(np.maximum(i, paces.kick))
        if paces is None:
            lead = np.minimum(
                np.searchsorted(schedule.time, schedule.time[i] + self.lead), last
            )
            due, planned_speed = schedule.acceleration[lead], schedule.speed[lead]
        else:
            lead = paces.ahead(i)
            due, planned_speed = paces.acceleration(lead), paces.speed(lead)
            # Past the finish, never faster than it goes (see the module).
            along = np.einsum("nk,nk->n", states[:, 3:6], self.tangents[i])
            share = np.clip(along / np.maximum(flying, 1e-6), 0.0, 1.0)
            share = np.where(i >= self.finish, share, 1.0)
            flying = share * flying
            due = (share * share)[:, None] * due
            planned_speed = share * planned_speed
        velocity = flying[:, None] * self.tangents[i] + self.kp * (
            self.points[i] - states[:, 0:3]
        )
        # The drag at the schedule's velocity there (at its own, a drone too
        # fast would be pushed faster), as the model has it: the rotors' on
        # the part of the velocity in their plane (tilted, it pushes up or
        # down too), the body's along the velocity.
        planned = planned_speed[:, None] * self.tangents[lead]
        axis = quaternion.to_matrix(states[:, 6:10])[:, :, 2]
        in_plane = planned - np.einsum("nk,nk->n", planned, axis)[:, None] * axis
        speed = np.linalg.norm(planned, axis=1)
        drag = self.rotor_drag * in_plane + (self.body_drag * speed)[:, None] * planned
        feedforward = due + drag
        return velocity, self.yaw[i], feedforward

    def _meet(self, drones: np.ndarray) -> None:
        """New drones (a mask), known by their measured hover thrust: the mass
        their loops work with, and their schedules."""
        env = self.env
        params, gains, _, _ = env.profile
        hover = env.measured_hover_thrust[drones]
        self.velocity.masses[drones] = np.minimum(
            thrust_newtons(hover, params) / GRAVITY, self.velocity.params.mass
        )
        if self.paces is not None:
            largest = gains.velocity.thrust_range[1] * GRAVITY / hover
            weakest = self.schedule.budget.thrust_high
            self.paces.assign(drones, scheduled_thrust(largest, weakest, self.reserve))

    def act(self, observations=None, rng=None) -> np.ndarray:
        env = self.env
        restarted = env.episode_steps == 0
        if np.any(restarted):
            self.progress[restarted] = 0
            self.velocity.reset(restarted)
            if self.knows_thrust:
                self._meet(restarted)
        states = env.flight.states if env.estimator is None else env.estimator.estimate
        velocity, yaw, feedforward = self.commands(states)
        attitude, thrust = self.velocity.update(velocity, yaw, states, feedforward)
        rates = np.where(
            (self.progress >= self.finish)[:, None],
            self.stopping.update(attitude, states),
            self.attitude.update(attitude, states),
        )
        return env.limits.actions(thrust, rates)


# How much of a lap the demonstrations last: ended laps start again, so a lap
# and a half shows every part of it (as phase 15b's 11 s for an 8.6 s lap).
DEMONSTRATED_LAPS = 1.5


def teach(env: CourseEnv, seed: int = 0, noise: float = 0.06) -> Agent:
    """A new agent that imitates the automatic teacher flying `env`'s drones
    for a lap and a half of its schedule (to rest after the finish); its
    info keeps the teacher's scheduled lap time (`teacher_lap_time`, the
    weakest drone's) and the usable thrust-to-weight it was planned for
    (`teacher_thrust_to_weight`)."""
    teacher = AutoTeacher(env)
    schedule = teacher.schedule
    steps = int(np.ceil(DEMONSTRATED_LAPS * schedule.end_time / env.step_time))
    agent = imitate(env, teacher.act, seed=seed, steps=steps, noise=noise)
    agent.info.update(
        teacher_lap_time=schedule.finish_time,
        teacher_thrust_to_weight=schedule.budget.thrust_to_weight,
    )
    return agent


# ---- the whole recipe (phase 17) ---------------------------------------------------
#
# From a course and a drone to a policy, as `train_realism --teacher`,
# `teacher_survey` and `taller train` run it: the drone's randomised lab over
# PX4's rate loop (`RANDOMISED_PX4_LAB` with the drone file's ranges and PX4
# parameters), the copy of the teacher flying `demonstrators` drones of it, then
# PPO with the other assistant's settings (phase 15b), the same for every drone and
# course: rollouts of 320 commands (6.4 s), the normaliser fixed, the policy's
# spread 0.035, a time weight of 1.5 against a crash of 12 and 1 per metre
# flown after the finish, an evaluation every 4 updates on 64 drawn drones,
# the copy itself competing for `best.npz`.

TEACHER_PPO = PPOSettings(
    learning_rate=1.5e-4,
    rollout_steps=320,
    minibatch_size=2048,
    gamma=0.997,
    gae_lambda=0.99,
    freeze_normalizer=True,
)
TEACHER_EXPLORATION = 0.035  # the policy's spread when PPO starts
TEACHER_WEIGHTS = replace(TRAINING_WEIGHTS, time=1.5, crash=12.0, overrun=1.0)
DEMONSTRATORS = 96  # drones the teacher flies for its copy, and PPO's
# Each drone at its own pace, the copy has a lap to learn for every thrust, not one
# for all: of 96 drones it learned them badly, by the luck of the draw (the X500
# on random0: 49 % of 256 drawn drones finished with one seed, 88 to 93 % with
# three others), and a short PPO did not win it back. Of 384 (phase 20, step 7),
# 96 to 97 % with the same four.
PACED_DEMONSTRATORS = 384
# The drawn drones a policy is measured on, never flown in training (which
# judges with seed 0): `train_realism`'s 256 since phase 12.
MEASURE_SEED = 12345
TEACHER_SEED = 17  # the demonstrations' draws: the training's seed plus this
# The largest error of the hover thrust a policy is told (phase 20), as a share of
# it: the measuring hover's own error is much smaller, but the thrust of a real
# drone changes after it (the battery sags); to be measured on the real drone.
HOVER_THRUST_ERROR = 0.03


def teacher_lab(drone: Drone, thrust: bool = True) -> Realism:
    """The world a drone learns in: its randomised lab over PX4's rate loop, its
    measured hover thrust shown (phase 20: its teacher then flies each drone at
    its own pace) unless `thrust` is False (as before: every drone at the
    weakest's)."""
    lab = realism_for(drone, RANDOMISED_PX4_LAB)
    return replace(lab, hover_thrust_error=HOVER_THRUST_ERROR if thrust else None)


def demonstrators(realism: Realism) -> int:
    """How many drones the teacher flies for its copy: more in a lab that shows
    the drones' hover thrust, where each flies at its own pace."""
    paced = realism.hover_thrust_error is not None
    return PACED_DEMONSTRATORS if paced else DEMONSTRATORS


def learn(
    course: Course,
    drone: Drone,
    steps: int,
    out: str | Path,
    agent: Agent | None = None,
    n: int = DEMONSTRATORS,
    workers: int = 1,
    stop: StopAfterFinish | None = None,
    seed: int = 0,
    record: bool = True,
    report: Callable[[dict[str, Any]], None] | None = None,
    realism: Realism | None = None,
) -> tuple[Agent, Any]:
    """A policy for a drone on a course, from the two alone (see above): the
    teacher's copy (or `agent`, one already made), then `steps` of PPO with
    n drones over `workers` processes in `out` (`training.train`, the
    planned path kept in its recordings). Returns the best agent (it keeps
    its world) and its evaluation. A PlanError says why the course is
    refused; a ValueError, that no demonstration finished. `realism`: the
    teacher's lab unless given (`train_realism --teacher` without
    `--px4-loop` gives the lab over Jineta's rate loop)."""
    realism = teacher_lab(drone) if realism is None else realism
    path = plan_path(course, drone.profile).polyline()
    if agent is None:
        demo = CourseEnv(
            course,
            n=demonstrators(realism),
            realism=realism,
            profile=drone.profile,
            stop=stop,
        )
        try:
            agent = teach(demo, seed=seed + TEACHER_SEED)
        finally:
            demo.close()
    agent.policy.log_std[:] = np.log(TEACHER_EXPLORATION)
    return train(
        course, steps, out, n=n, seed=seed, settings=TEACHER_PPO,
        weights=TEACHER_WEIGHTS, evaluate_every=4, agent=agent,
        margin=TRAINING_MARGIN, report=report, workers=workers,
        realism=realism, stop=stop, record=record, drone=drone,
        judge_initial=True, path=path,
    )  # fmt: skip
