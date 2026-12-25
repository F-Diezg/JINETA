"""The automatic teacher's plan (phase 16), part two: how fast along the path.

A path says where to fly; a schedule says how fast at every point of it. The
fastest schedule a drone can fly is set by what it can push: its thrust (a
multirotor pushes only along its thrust axis, by tilting), the most it may
tilt, and the drag of the air. This is the time parametrisation of a path, a
classical problem of robotics (Bobrow, Dubowsky and Gibson 1985; Shin and
McKay 1985), solved here in its usual way.

Along the path, at arc length s, flying at speed v = ds/dt and speeding up by
u = dv/dt, the drone's acceleration is

    a = u t + v^2 k

(t the unit tangent, k the curvature vector d2p/ds2: the turn asks v^2 / R
towards its inside). The rotors must provide a - g plus what the drag takes
away, d(v) along t: the thrust per unit mass

    f = (u + d(v)) t + v^2 k - g,    g = [0, 0, 9.81] (NED: down).

The drone can do it if f is inside its budget (`Budget`, the weakest drone of
its file's ranges): |f| at most what its weakest drawn rotors give at the top
of the thrust range, its upward part at least what the strongest give at the
bottom (a multirotor cannot pull down: thrust is how it brakes a fall), and
tilted from the vertical by at most the velocity loop's largest tilt. Those
three are a ball, a half-space and a cone: convex, so on the line of f as u
changes (v fixed) they leave one interval of u + d (`interval`), or none.

The drag is not known exactly (its range runs from half to double): the
schedule is one every drawn drone can fly. Speeding up it counts the most
drag, braking the least: u lies in [lo - d_least, hi - d_most].

The schedule, on the path's table (every 1 cm), in x = v^2, which changes by
2 u ds over a step ds with u held from one point to the next (u possible at
the point where the step starts, at its speed):
  1. the speed limit at every point: the fastest v for which some u is
     possible for every drag (in a turn the v^2 k part outgrows the budget);
  2. a backward pass from rest at the end of the stop run: at every point
     the fastest speed, within the limit, from which braking as hard as
     possible still reaches the next point no faster than its own (found by
     halving): the speeds from which the rest of the path can be flown;
  3. a forward pass from rest at the start: speeding up as much as
     possible, never above what the backward pass allows.
Every step then keeps u within the budget, the turns included (clipping the
speed to the limit curve would not: its slope is not always a possible u;
this is the reachability form of the method, Pham and Pham 2018). The time to
each point follows from the speed: dt = ds / v, the mean of the two ends of
each step (exact for a constant u).

A family of schedules (phase 20, `ScheduleFamily`). When the drone's own thrust
is known, each drone can be timed for its own. Solving a schedule takes a third
of a second, too long for every drawn drone, so the path is timed for a few
thrusts from the weakest to the strongest and a drone's schedule is mixed from
its two neighbours', in x = v^2 and u, with the same weights at every point.
Mixing v^2 (not v) keeps the mixture a schedule:
  - x still changes by 2 u ds from one point to the next: that relation is
    linear in x and u, so what holds for both neighbours holds for the mixture;
  - the thrust it asks, u t + x k - g and the drag, lies between its
    neighbours', and the ball, the half-space and the cone are convex: with a
    thrust between two thrusts, mixed with the same weights, it is inside the
    budget of that thrust. (The rotors' drag goes with v, not v^2: what that
    adds is less than 0.01 m/s^2, tested.)
It is a little slower than the drone's own fastest schedule, never faster.

The reserve (`RESERVE`). A drone timed at its own limit has no thrust left to
correct with, and crashes (measured: 0-16 % of the X500s finish the first
course). The schedule is given all but a share of the drone's thrust
(`scheduled_thrust`), and never less than the weakest drawn drone's: no drone is
slower than when all flew the weakest's schedule.
"""

import math
from dataclasses import dataclass, field, replace

import numpy as np

from jineta.campo.course import Course
from jineta.core.environment import GRAVITY
from jineta.jinete.profiles import MultirotorProfile
from jineta.picadero.drone import Drone
from jineta.picadero.plan import CoursePath, PlanError, plan_path
from jineta.picadero.randomization import Randomization

SPEED_CAP = 40.0  # m/s: the bisection's upper end, far above any indoor speed
BISECTIONS = 40  # halvings of the speed limit's search (40 m/s / 2^40)


@dataclass(frozen=True)
class Budget:
    """What every drone drawn from a file's ranges can do (see the module).

    thrust_high: the largest thrust per unit mass of the weakest drawn drone
        (the top of the thrust range, its weakest rotors, its largest mass)
        [m/s^2]; tau = thrust_high / g is its usable thrust-to-weight.
    thrust_low: the smallest upward thrust per unit mass, for the strongest
        drawn drone (the bottom of the thrust range) [m/s^2].
    max_tilt: the velocity loop's largest tilt [rad].
    rotor_drag, body_drag: the drag's deceleration along the velocity, d(v) =
        rotor * v + body * v^2, as (least, most) [1/s] and [1/m].
    jerk: how fast a turn's acceleration may change [m/s^3]: tilting at its
        attitude loop's largest rate w changes the sideways acceleration by
        about g w (inf: no limit).
    """

    thrust_high: float
    thrust_low: float
    max_tilt: float
    rotor_drag: tuple[float, float] = (0.0, 0.0)
    body_drag: tuple[float, float] = (0.0, 0.0)
    jerk: float = math.inf

    def __post_init__(self) -> None:
        if not 0.0 <= self.thrust_low < GRAVITY < self.thrust_high:
            raise ValueError(
                "the thrust per unit mass must satisfy 0 <= low < g < high: a "
                "drone too weak to hover cannot be scheduled"
            )
        if not 0.0 < self.max_tilt < np.pi / 2:
            raise ValueError("max_tilt must be between 0 and pi/2 rad")
        for name in ("rotor_drag", "body_drag"):
            low, high = getattr(self, name)
            if not 0.0 <= low <= high:
                raise ValueError(f"{name} must be a range 0 <= least <= most")
        if not self.jerk > 0.0:
            raise ValueError("jerk must be > 0")

    @property
    def thrust_to_weight(self) -> float:
        """The weakest drone's usable thrust-to-weight."""
        return self.thrust_high / GRAVITY

    def drag(self, v: float) -> tuple[float, float]:
        """The drag's deceleration at speed v [m/s^2]: (least, most)."""
        return (
            self.rotor_drag[0] * v + self.body_drag[0] * v * v,
            self.rotor_drag[1] * v + self.body_drag[1] * v * v,
        )

    @classmethod
    def of(cls, drone: Drone) -> "Budget":
        """The budget of a drone file: its profile, its thrust range and its
        ranges (`Drone.ranges`: factors on the profile's numbers)."""
        return cls.drawn(drone.profile, drone.ranges)

    @classmethod
    def drawn(cls, profile: MultirotorProfile, ranges: Randomization) -> "Budget":
        """The budget of the drones drawn from `ranges` around `profile`."""
        p, r = profile.params, ranges
        low, high = profile.gains.velocity.thrust_range
        rotors = len(p.rotors)
        k = p.thrust_coefficient
        w = p.max_rotor_speed
        weakest = rotors * k * r.thrust_coefficient[0] * (w * r.max_rotor_speed[0]) ** 2
        strongest = (
            rotors * k * r.thrust_coefficient[1] * (w * r.max_rotor_speed[1]) ** 2
        )
        light, heavy = p.mass * r.mass[0], p.mass * r.mass[1]
        # Rotor drag: c * Omega * v at each hub (picadero's multirotor model);
        # Omega at least the lightest, strongest drone's hover speed, at most
        # the fastest drawn rotor speed.
        hover = math.sqrt(light * GRAVITY / (rotors * k * r.thrust_coefficient[1]))
        fastest = w * r.max_rotor_speed[1]
        c = p.rotor_drag_coefficient
        area = np.asarray(p.body_drag_area, dtype=float)
        rho = p.reference_density
        return cls(
            thrust_high=high * weakest / heavy,
            thrust_low=low * strongest / light,
            max_tilt=profile.gains.velocity.max_tilt,
            rotor_drag=(
                rotors * c * r.rotor_drag[0] * hover / heavy,
                rotors * c * r.rotor_drag[1] * fastest / light,
            ),
            body_drag=(
                0.5 * rho * float(np.min(area)) * r.body_drag[0] / heavy,
                0.5 * rho * float(np.max(area)) * r.body_drag[1] / light,
            ),
            jerk=GRAVITY * float(np.min(profile.gains.attitude.rate_limit[0:2])),
        )


def interval(
    c: np.ndarray, t: np.ndarray, budget: Budget
) -> tuple[float, float] | None:
    """The values of w (= u + d) for which f = w t + c is inside the budget
    (ball, half-space, upper cone), as (lowest, highest), or None. `t` is a
    unit vector, `c` = v^2 k - g (NED)."""
    cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
    tx, ty, tz = float(t[0]), float(t[1]), float(t[2])
    lo, hi = -math.inf, math.inf
    # The ball: |c + w t|^2 <= F^2, a quadratic in w with leading term 1.
    ct = cx * tx + cy * ty + cz * tz
    disc = ct * ct - (cx * cx + cy * cy + cz * cz - budget.thrust_high**2)
    if disc < 0.0:
        return None
    root = math.sqrt(disc)
    lo, hi = -ct - root, -ct + root
    # The half-space: the upward part -(cz + w tz) at least thrust_low.
    need = budget.thrust_low + cz  # -w tz >= need
    if tz < 0.0:
        lo = max(lo, need / -tz)
    elif tz > 0.0:
        hi = min(hi, -need / tz)
    elif need > 0.0:
        return None
    if lo > hi:
        return None
    # The cone: |f_xy|^2 <= T^2 f_up^2 (with f_up >= 0, already kept above):
    # a w^2 + b w + e <= 0.
    t2 = math.tan(budget.max_tilt) ** 2
    a = tx * tx + ty * ty - t2 * tz * tz
    b = 2.0 * (cx * tx + cy * ty - t2 * cz * tz)
    e = cx * cx + cy * cy - t2 * cz * cz
    scale = 1.0 + abs(b) + abs(e)
    if abs(a) <= 1e-12 * scale:
        # A line parallel to the cone's side: one bound.
        if abs(b) <= 1e-12 * scale:
            return (lo, hi) if e <= 0.0 else None
        if b > 0.0:
            hi = min(hi, -e / b)
        else:
            lo = max(lo, -e / b)
    else:
        disc = b * b - 4.0 * a * e
        if a > 0.0:
            # Inside the cone on a bounded piece of the line.
            if disc < 0.0:
                return None
            root = math.sqrt(disc)
            r1, r2 = sorted(((-b - root) / (2 * a), (-b + root) / (2 * a)))
            lo, hi = max(lo, r1), min(hi, r2)
        elif disc > 0.0:
            # Outside two roots; the upper nappe is the ray where f_up grows,
            # which the half-space has already chosen: cut out the gap.
            root = math.sqrt(disc)
            r1, r2 = sorted(((-b - root) / (2 * a), (-b + root) / (2 * a)))
            if tz < 0.0:
                lo = max(lo, r2)
            elif tz > 0.0:
                hi = min(hi, r1)
            else:  # pragma: no cover - a < 0 needs tz != 0
                return None
    return (lo, hi) if lo <= hi else None


def _robust(c: np.ndarray, t: np.ndarray, v: float, budget: Budget):
    """The values of u possible at speed v whatever the drag, or None."""
    span = interval(c, t, budget)
    if span is None:
        return None
    least, most = budget.drag(v)
    lo, hi = span[0] - least, span[1] - most
    return (lo, hi) if lo <= hi else None


@dataclass(frozen=True)
class Schedule:
    """The fastest schedule along a course's path that every drone of a
    budget can fly (see the module), on the path's table: `speed` (k,)
    [m/s], `along` (k,) the speeding up u [m/s^2] (to the next point; 0 at
    the end), `time` (k,) [s] from the start, `limit` (k,) the speed limit
    [m/s] and `acceleration` (k, 3) NED [m/s^2] (u t + v^2 k)."""

    plan: CoursePath
    budget: Budget
    rest: float | None = None
    speed: np.ndarray = field(init=False, repr=False)
    along: np.ndarray = field(init=False, repr=False)
    time: np.ndarray = field(init=False, repr=False)
    limit: np.ndarray = field(init=False, repr=False)
    acceleration: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        path = self.plan.path
        s, tangents, curvatures = path.s, path.tangents, path.curvatures
        count = len(s)
        gravity = np.array([0.0, 0.0, GRAVITY])
        budget = self.budget

        def possible(i: int, v: float):
            return _robust(v * v * curvatures[i] - gravity, tangents[i], v, budget)

        limit = np.empty(count)
        for i in range(count):
            if possible(i, SPEED_CAP) is not None:
                limit[i] = SPEED_CAP
                continue
            low, high = 0.0, SPEED_CAP
            if possible(i, 0.0) is None:
                raise ValueError(
                    f"the drone cannot even hover on the path at s = {s[i]:.2f} m"
                )
            for _ in range(BISECTIONS):
                middle = 0.5 * (low + high)
                if possible(i, middle) is None:
                    high = middle
                else:
                    low = middle
            limit[i] = low
        # The turn's acceleration v^2 k changes by v^3 dk/ds per second along
        # the path: at most the budget's jerk.
        change = np.linalg.norm(np.gradient(curvatures, s, axis=0), axis=1)
        with np.errstate(divide="ignore"):
            turning = np.cbrt(budget.jerk / change)
        limit = np.minimum(limit, turning)
        ds = np.diff(s)

        def stops_in_time(i: int, x: float, bound: float) -> bool:
            span = possible(i, math.sqrt(x))
            return span is not None and x + 2.0 * span[0] * ds[i] <= bound

        # Backward: the fastest speeds from which the rest can be flown, at
        # rest from `rest` on.
        last = count - 1
        if self.rest is not None:
            if not self.plan.finish_s < self.rest <= s[-1]:
                raise ValueError("rest must lie past the finish, on the path")
            last = int(np.searchsorted(s, self.rest))
        reachable = np.empty(count)
        reachable[last:] = 0.0
        for i in range(last - 1, -1, -1):
            top = limit[i] ** 2
            if stops_in_time(i, top, reachable[i + 1]):
                reachable[i] = top
                continue
            if not stops_in_time(i, 0.0, reachable[i + 1]):
                raise ValueError(
                    f"the drone cannot slow down enough at s = {s[i]:.2f} m"
                )
            low, high = 0.0, top
            for _ in range(BISECTIONS):
                middle = 0.5 * (low + high)
                if stops_in_time(i, middle, reachable[i + 1]):
                    low = middle
                else:
                    high = middle
            reachable[i] = low
        # Forward: from rest, as fast as the budget and the backward pass allow.
        squared = np.empty(count)
        squared[0] = 0.0
        for i in range(count - 1):
            span = possible(i, math.sqrt(squared[i]))
            squared[i + 1] = max(
                0.0, min(reachable[i + 1], squared[i] + 2.0 * span[1] * ds[i])
            )
        speed = np.sqrt(squared)
        along = np.append(np.diff(squared) / (2.0 * ds), 0.0)
        steps = np.where(speed[1:] + speed[:-1] > 0.0, speed[1:] + speed[:-1], np.inf)
        time = np.concatenate([[0.0], np.cumsum(2.0 * ds / steps)])
        acceleration = along[:, None] * tangents + (speed**2)[:, None] * curvatures
        for name, value in (
            ("speed", speed),
            ("along", along),
            ("time", time),
            ("limit", limit),
            ("acceleration", acceleration),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    def time_at(self, s: np.ndarray) -> np.ndarray:
        """The time [s] at which the schedule reaches arc lengths s."""
        return np.interp(s, self.plan.path.s, self.time)

    @property
    def gate_times(self) -> np.ndarray:
        """When every gate's centre is reached [s]."""
        return self.time_at(self.plan.gate_s)

    @property
    def finish_time(self) -> float:
        """The scheduled lap time: the last gate's centre [s]."""
        return float(self.gate_times[-1])

    @property
    def end_time(self) -> float:
        """When the drone is scheduled to be at rest at the end of the stop
        run [s]."""
        return float(self.time[-1])

    def speed_at(self, s: np.ndarray) -> np.ndarray:
        return np.interp(s, self.plan.path.s, self.speed)


# The share of its thrust a drone's own schedule leaves for correcting (phase 20).
# Agreed with the author to be from 15 % to 20 %. On 21 courses (the first and
# 20 random ones, 128 drawn X500s each) the teacher finishes 91.7 % at 15 %, 94.6
# % at 17.5 % and 96.4 % at 20 %, against 95.7 % with every drone at the weakest's
# pace, in 5.74, 5.94, 6.14 and 6.30 s: the fastest within 2 points.
RESERVE = 0.175
LEVELS = 5  # thrusts a family is solved for (the mixture within 0.5 % of the exact)


def thrust_span(profile: MultirotorProfile, ranges: Randomization) -> np.ndarray:
    """The largest thrusts per unit mass (at the top of the thrust range) of the
    weakest and the strongest drone drawn from `ranges` [m/s^2] (2,)."""
    p, r = profile.params, ranges
    top = len(p.rotors) * p.thrust_coefficient * p.max_rotor_speed**2 / p.mass
    top *= profile.gains.velocity.thrust_range[1]
    return np.array(
        [
            top * r.thrust_coefficient[i] * r.max_rotor_speed[i] ** 2 / r.mass[1 - i]
            for i in (0, 1)
        ]
    )


def scheduled_thrust(
    thrust: np.ndarray, weakest: float, reserve: float = RESERVE
) -> np.ndarray:
    """The thrust per unit mass a drone is timed for, from the largest it has
    (n,) [m/s^2]: all but the reserve, at least the weakest drawn drone's."""
    return np.maximum((1.0 - reserve) * np.asarray(thrust, dtype=float), weakest)


@dataclass(frozen=True)
class DroneSchedules:
    """The schedules of n drones along one path (`ScheduleFamily.mix`), on the
    path's table (k points): `squared` (n, k) the speeds squared [m^2/s^2],
    `along` (n, k) the speeding up [m/s^2] and `time` (n, k) [s]."""

    plan: CoursePath
    squared: np.ndarray
    along: np.ndarray
    time: np.ndarray

    @property
    def speed(self) -> np.ndarray:
        return np.sqrt(self.squared)

    @property
    def finish_times(self) -> np.ndarray:
        """Every drone's scheduled lap time (n,) [s]."""
        s = self.plan.path.s
        return np.array([np.interp(self.plan.finish_s, s, t) for t in self.time])


@dataclass(frozen=True)
class ScheduleFamily:
    """One path timed for several thrusts, the weakest first (see the module):
    `mix` gives any drone between them its own schedule."""

    schedules: tuple[Schedule, ...]
    thrusts: np.ndarray = field(init=False, repr=False)
    squared: np.ndarray = field(init=False, repr=False)
    along: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        schedules = tuple(self.schedules)
        if not schedules:
            raise ValueError("a family needs at least one schedule")
        if any(s.plan is not schedules[0].plan for s in schedules):
            raise ValueError("the schedules of a family follow one path")
        thrusts = np.array([s.budget.thrust_high for s in schedules])
        if np.any(np.diff(thrusts) <= 0.0):
            raise ValueError("the thrusts of a family must grow")
        object.__setattr__(self, "schedules", schedules)
        for name, value in (
            ("thrusts", thrusts),
            ("squared", np.array([s.speed**2 for s in schedules])),
            ("along", np.array([s.along for s in schedules])),
        ):
            value.flags.writeable = False
            object.__setattr__(self, name, value)

    @property
    def plan(self) -> CoursePath:
        return self.schedules[0].plan

    def mix(self, thrust: np.ndarray) -> DroneSchedules:
        """The schedules of drones timed for these thrusts per unit mass (n,)
        [m/s^2]; one outside the family gets its weakest or strongest."""
        levels = np.arange(len(self.thrusts), dtype=float)
        place = np.interp(np.asarray(thrust, dtype=float), self.thrusts, levels)
        low = np.floor(place).astype(int)
        high = np.minimum(low + 1, len(self.thrusts) - 1)
        w = (place - low)[:, None]
        squared = (1.0 - w) * self.squared[low] + w * self.squared[high]
        along = (1.0 - w) * self.along[low] + w * self.along[high]
        speed = np.sqrt(squared)
        both = speed[:, 1:] + speed[:, :-1]
        steps = 2.0 * np.diff(self.plan.path.s) / np.where(both > 0.0, both, np.inf)
        time = np.zeros_like(squared)
        np.cumsum(steps, axis=1, out=time[:, 1:])
        return DroneSchedules(self.plan, squared, along, time)


def teacher_family(
    plan: CoursePath,
    profile: MultirotorProfile,
    ranges: Randomization,
    reserve: float = RESERVE,
    levels: int = LEVELS,
) -> ScheduleFamily:
    """The automatic teacher's schedules for the drones drawn from `ranges`,
    from the weakest's (`teacher_schedule`) to the strongest's less the reserve,
    evenly spaced. Only the thrust changes between them: the drag, the tilt
    and the least thrust stay the worst of the ranges, since nothing tells the
    drones apart in them. One schedule alone when the reserve leaves even the
    strongest no more than the weakest has."""
    if not 0.0 <= reserve < 1.0:
        raise ValueError("reserve must be in [0, 1)")
    if levels < 2:
        raise ValueError("levels must be >= 2")
    budget = Budget.drawn(profile, ranges)
    weakest = budget.thrust_high
    top = float(scheduled_thrust(thrust_span(profile, ranges)[1], weakest, reserve))
    if top <= weakest * (1.0 + 1e-9):
        return ScheduleFamily((teacher_schedule(plan, budget),))
    return ScheduleFamily(
        tuple(
            teacher_schedule(plan, replace(budget, thrust_high=float(thrust)))
            for thrust in np.linspace(weakest, top, levels)
        )
    )


def teacher_schedule(plan: CoursePath, budget: Budget) -> Schedule:
    """The automatic teacher's schedule along a planned path: the fastest for
    the budget, coming to rest half way down the stop run (phase 16, step 5:
    the other half kept for the drones that brake worse)."""
    run = plan.path.length - plan.finish_s
    return Schedule(plan, budget, rest=plan.finish_s + run / 2)


def plan_words(
    course: Course, drone: Drone, thrust: bool = True
) -> tuple[np.ndarray | None, str]:
    """(Phase 17: what a preview and `taller train` say before flying.) The
    teacher's path through the course for the drone (points to draw)
    and a line about it: its length and its schedule's lap time, or why the
    course is refused (no path). With `thrust` (phase 20: the drones flown each at
    its own pace), the strongest drone's lap time too."""
    try:
        plan = plan_path(course, drone.profile)
    except PlanError as error:
        return None, f"refused: {error}"
    schedule = teacher_schedule(plan, Budget.of(drone))
    words = (
        f"the teacher's path {plan.finish_s:.1f} m to the finish, "
        f"{schedule.finish_time:.2f} s for the weakest drawn {drone.name}"
    )
    if thrust:
        _, strongest = thrust_span(drone.profile, drone.ranges)
        most = float(scheduled_thrust(strongest, schedule.budget.thrust_high))
        fastest = teacher_schedule(plan, replace(schedule.budget, thrust_high=most))
        words += f", {fastest.finish_time:.2f} s for the strongest"
    return plan.polyline(), words
