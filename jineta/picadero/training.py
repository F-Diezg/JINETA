"""Training a policy on a course, and measuring it.

`train` runs PPO (`jineta.doma`) on a `CourseEnv` and, after every update,
writes a row of the training log (CSV: how the episodes ended, the lap times, the
diagnostics of the update). Every `evaluate_every` updates and at the end it
flies the deterministic policy (the mean action) and keeps
the best agent so far (`best.npz`: the fastest finished lap; while none
finishes, the most gates), and the last one (`last.npz`).

`evaluate` measures an agent on a course the way the baseline is measured: the
deterministic policy's lap (status, lap time, closest approach to anything), and
its robustness: the success rate of `n` laps with the actions drawn from the
policy (its exploration noise standing in for the imperfections of a real
flight, until phase 12 randomises the vehicle).

Recordings (phase 13): the laps an evaluation flies can be kept
(`record=True`): the mean action's lap and the first `RECORDED_LAPS` of the
others (with the policy's noise, or drawn drones). A training keeps them: at
every evaluation it writes them to `out/laps/<steps>.json`
(`picadero.recording`) and the agent that flew them to
`out/agents/<steps>.npz`, `<steps>` the steps the agent had been trained for
(12 digits, so the files sort in order). Recording flies nothing more: the laps
are the evaluation's own.
"""

import csv
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from jineta.campo.course import Course
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPO, PPOSettings
from jineta.escuadron.referee import CRASHED, FINISHED, STATUS_NAMES, TIMEOUT
from jineta.guarnes.build import Recipe
from jineta.picadero.drone import IRIS_DRONE, Drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.parallel import CourseEnvPart, CourseSetEnvPart, make_parallel
from jineta.picadero.realism import IDEAL, Realism
from jineta.picadero.recording import (
    DroneShape,
    Lap,
    Recording,
    drone_shape,
    laps_from_flight,
    write_recording,
)
from jineta.picadero.reward import RewardWeights
from jineta.picadero.world import (
    WORLD_KEY,
    World,
    realism_label,
    world_info,
)

# The reward the policies of phase 11 are trained with (found by measurement;
# the decision log of phase 11 has the experiments).
TRAINING_WEIGHTS = RewardWeights(progress=1.0, gate=1.0, crash=5.0, time=0.25)
# The safety margin of training [m]: the baseline's laps are robust only if they
# keep 5 cm from everything, so the policy is trained to keep it too.
TRAINING_MARGIN = 0.05
# Recordings (phase 13): laps kept besides the mean action's, and where a
# training writes them and the agents that flew them.
RECORDED_LAPS = 8
LAPS_FOLDER = "laps"
AGENTS_FOLDER = "agents"

LOG_COLUMNS = (
    "iteration",
    "steps",
    "seconds",
    "episodes",
    "finished",
    "crashed",
    "timeout",
    "mean_return",
    "mean_length",
    "mean_lap_time",
    "best_lap_time",
    "policy_loss",
    "value_loss",
    "approx_kl",
    "clip_fraction",
    "explained_variance",
    "std",
    "learning_rate",
    "eval_status",
    "eval_lap_time",
    "eval_gates",
    "crashed_after_finish",
    "timeout_after_finish",
)


def endings(status: np.ndarray, crossed: np.ndarray) -> dict[str, int]:
    """How laps ended (phase 17), from their statuses (codes of
    `escuadron.referee`) and whether they crossed the last gate: finished,
    crashed, timeout, and of those, the laps that crossed the finish first and
    then touched something while stopping (`crashed_after_finish`) or did not
    stop in time (`timeout_after_finish`; both only with a stop rule)."""
    status = np.asarray(status)
    crossed = np.asarray(crossed, dtype=bool)
    return {
        "finished": int(np.sum(status == FINISHED)),
        "crashed": int(np.sum(status == CRASHED)),
        "timeout": int(np.sum(status == TIMEOUT)),
        "crashed_after_finish": int(np.sum((status == CRASHED) & crossed)),
        "timeout_after_finish": int(np.sum((status == TIMEOUT) & crossed)),
    }


def after_finish(counts: dict[str, int], n: int) -> str:
    """The laps that crossed the finish and did not stop (`endings`), as
    words: "" when there are none."""
    parts = []
    if counts["crashed_after_finish"]:
        share = 100 * counts["crashed_after_finish"] / n
        parts.append(f"{share:.1f} % crossed the finish and crashed stopping")
    if counts["timeout_after_finish"]:
        share = 100 * counts["timeout_after_finish"] / n
        parts.append(f"{share:.1f} % crossed it and did not stop in time")
    return "; ".join(parts)


def thirds(
    hover_thrust: np.ndarray, status: np.ndarray, lap_time: np.ndarray
) -> list[dict[str, Any]]:
    """How the weakest, the middle and the strongest third of the drones flew
    (phase 20), by their true hover thrusts (n,): of each, how many (`n`),
    how many finished, their mean lap time (`seconds`, None if none did) and
    the least and most thrust-to-weight ratio in it (1 / hover thrust). The
    drones' numbers are the policy's to tell apart, so a mean over all of them
    hides whether the strong ones fly faster."""
    done = np.asarray(status) == FINISHED
    order = np.argsort(-np.asarray(hover_thrust), kind="stable")
    result = []
    for part in np.array_split(order, 3):
        times = np.asarray(lap_time)[part][done[part]]
        ratios = 1.0 / np.asarray(hover_thrust)[part]
        result.append(
            {
                "n": len(part),
                "finished": len(times),
                "seconds": float(np.mean(times)) if len(times) else None,
                "thrust_to_weight": [float(min(ratios)), float(max(ratios))]
                if len(part)
                else None,
            }
        )
    return result


@dataclass
class Evaluation:
    """How an agent flies a course.

    status, lap_time, gates: the deterministic policy's lap (lap_time nan unless
        it finished).
    clearance: its closest approach to a wall, the ceiling, an obstacle or a
        frame [m] (negative: it touched).
    success_rate, mean_lap_time: over the laps flown with the policy's own
        noise (mean_lap_time over those that finished; nan if none did).
    lap_times: those laps' times (nan where they did not finish).
    laps: with `record`, the deterministic lap and the first noisy ones.
    """

    status: str
    lap_time: float
    gates: int
    clearance: float
    success_rate: float
    mean_lap_time: float
    lap_times: np.ndarray = field(repr=False)
    laps: tuple[Lap, ...] = field(default=(), repr=False)

    @property
    def finished(self) -> bool:
        return self.status == "finished"


def fly(
    agent: Agent,
    env: CourseEnv,
    rng: np.random.Generator | None = None,
    record: bool = False,
    seed: int = 0,
) -> dict[str, Any]:
    """One lap per drone of `env` with the agent (the mean action without `rng`,
    drawn from the policy with it), the environment reset with `seed` (its own
    random draws: sensors' noise, randomised drones). Returns statuses (n,), lap
    times (n,; nan unless finished), gates passed (n,; all of them for a lap
    that crossed the last gate), whether each crossed the last gate (n,:
    `crossed`, also a lap that then crashed or did not stop with a stop rule),
    clearances (n,: the closest approach to a wall, the ceiling, an obstacle
    or a frame before the lap's last step), the drones' true hover thrusts
    (n,; `hover_thrust`, phase 20) and, if `record`:

        states        drone 0's states after every environment step until its
                      lap ended (steps + 1, state size)
        flights       for every drone, {"times": (k,), "states": (k, size)}:
                      its lap clock and true state at the start and after every
                      environment step until its lap ended (where it ended)
        pass_times    (n, gates) [s] when each gate was crossed (nan if not; a
                      gate crossed in the step a lap ended by a crash or a
                      time-out is not seen, as in `gates`)
        crash_time, crash_point, crash_kind
                      (n,), (n, 3), (n,): where a lap ended by touching
                      something (the moment, the centre of mass then, the
                      monitor's kind: "room", "obstacle", "gate" or "floor");
                      nan and "" where it did not
    """
    observations, _ = env.reset(seed=seed)
    n = env.n
    hover_thrust = env.hover_thrust.copy()
    status = np.full(n, -1)
    lap_time = np.full(n, np.nan)
    gates = np.zeros(n, dtype=int)
    crossed = np.zeros(n, dtype=bool)
    crossing_time = np.full(n, np.nan)
    clearance = np.full(n, np.inf)
    referee = env.flight.referee
    states = [env.flight.states[0].copy()] if record else []
    tracks = [env.flight.states.copy()] if record else []
    clocks = [env.flight.clock.copy()] if record else []
    samples = np.ones(n, dtype=int)
    pass_times = np.full((n, len(env.course.gates)), np.nan)
    crash_time = np.full(n, np.nan)
    crash_point = np.full((n, 3), np.nan)
    crash_check = np.full(n, -1)
    limit = int(np.ceil(env.course.time_limit / env.step_time)) + 1
    for _ in range(limit):
        flying = status < 0
        actions = agent.act(observations, rng)
        observations, _, terminated, truncated, info = env.step(actions)
        done = (terminated | truncated) & flying
        going_on = flying & ~done
        margins = referee.monitor.margins(env.flight.states)[:, :-1].min(axis=1)
        clearance = np.where(going_on, np.minimum(clearance, margins), clearance)
        gates = np.where(going_on, referee.passed, gates)
        status[done] = info["status"][done]
        lap_time[done] = info["lap_time"][done]
        crossed[done] = info["crossed"][done]
        crossing_time[done] = info["crossing_time"][done]
        if record:
            if flying[0]:
                states.append(info["final_state"][0].copy())
            tracks.append(info["final_state"].copy())
            clocks.append(info["final_clock"].copy())
            samples = np.where(flying, samples + 1, samples)
            pass_times = np.where(going_on[:, None], referee.pass_time, pass_times)
            crash_time = np.where(done, info["crash_time"], crash_time)
            crash_point = np.where(done[:, None], info["crash_point"], crash_point)
            crash_check = np.where(done, info["crash_check"], crash_check)
        if np.all(status >= 0):
            break
    gates = np.where(crossed, len(env.course.gates), gates)
    result = {
        "status": status,
        "lap_time": lap_time,
        "gates": gates,
        "crossed": crossed,
        "clearance": clearance,
        "hover_thrust": hover_thrust,
    }
    if record:
        result["states"] = np.array(states)
        tracks_array, clocks_array = np.array(tracks), np.array(clocks)
        result["flights"] = [
            {"times": clocks_array[:k, i], "states": tracks_array[:k, i]}
            for i, k in enumerate(samples)
        ]
        # The last gate of a lap that crossed it may be crossed in the step that
        # ended the lap (without a stop rule, always): its time is the
        # environment's.
        last = pass_times[:, -1]
        pass_times[:, -1] = np.where(crossed & np.isnan(last), crossing_time, last)
        result["pass_times"] = pass_times
        result["crash_time"] = crash_time
        result["crash_point"] = crash_point
        kinds = referee.monitor.kinds
        result["crash_kind"] = np.array(
            [kinds[c] if c >= 0 else "" for c in crash_check], dtype=object
        )
    return result


def evaluate(
    agent: Agent,
    course: Course,
    n: int = 64,
    seed: int = 0,
    record: bool = False,
    **env_kwargs: Any,
) -> Evaluation:
    """The deterministic lap and the success rate of n laps flown with the
    policy's noise (seeded); with `record`, those laps are kept (`laps`)."""
    single = fly(agent, CourseEnv(course, n=1, **env_kwargs), record=record)
    noisy = fly(
        agent,
        CourseEnv(course, n=n, **env_kwargs),
        np.random.default_rng(seed),
        record=record,
    )
    finished = noisy["status"] == FINISHED
    times = np.where(finished, noisy["lap_time"], np.nan)
    laps: tuple[Lap, ...] = ()
    if record:
        keep = range(min(n, RECORDED_LAPS))
        laps = (
            *laps_from_flight(single, [0], ["mean action"]),
            *laps_from_flight(noisy, keep, [f"noisy {i + 1}" for i in keep]),
        )
    return Evaluation(
        status=STATUS_NAMES[single["status"][0]],
        lap_time=float(single["lap_time"][0]),
        gates=int(single["gates"][0]),
        clearance=float(single["clearance"][0]),
        success_rate=float(np.mean(finished)),
        mean_lap_time=float(np.nanmean(times)) if np.any(finished) else float("nan"),
        lap_times=times,
        laps=laps,
    )


@dataclass
class DrawnEvaluation:
    """How the mean action flies n drones of a course drawn by the realism's
    randomisation (each its own numbers, latency and sensor noise; phase 12).

    success_rate: the share of the n laps that finished (with a stop rule: and
        stopped).
    mean_lap_time: over those (nan if none).
    lap_times, clearances, gates: per drone.
    laps: with `record`, the laps of the first drones.
    statuses, crossed: per drone, how its lap ended (codes of
        `escuadron.referee`) and whether it crossed the last gate (`endings`
        counts them).
    hover_thrust: per drone, its true one (`thirds` splits the drones by it).
    """

    success_rate: float
    mean_lap_time: float
    lap_times: np.ndarray = field(repr=False)
    clearances: np.ndarray = field(repr=False)
    gates: np.ndarray = field(repr=False)
    laps: tuple[Lap, ...] = field(default=(), repr=False)
    statuses: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    crossed: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)
    hover_thrust: np.ndarray = field(default_factory=lambda: np.zeros(0), repr=False)

    def endings(self) -> dict[str, int]:
        """How the n laps ended (`endings`)."""
        return endings(self.statuses, self.crossed)


def evaluate_drawn(
    agent: Agent,
    course: Course,
    n: int = 64,
    seed: int = 0,
    record: bool = False,
    keep: int = RECORDED_LAPS,
    **env_kwargs: Any,
) -> DrawnEvaluation:
    """The mean action flown by n drones at once (their draws seeded): how many
    of the drones the policy flies, and how fast; with `record`, the laps of
    the first `keep` drones are kept (`laps`; `RECORDED_LAPS` by default)."""
    lap = fly(agent, CourseEnv(course, n=n, **env_kwargs), seed=seed, record=record)
    finished = lap["status"] == FINISHED
    times = np.where(finished, lap["lap_time"], np.nan)
    laps: tuple[Lap, ...] = ()
    if record:
        kept = range(min(n, keep))
        laps = tuple(
            laps_from_flight(lap, kept, [f"drawn drone {i + 1}" for i in kept])
        )
    return DrawnEvaluation(
        success_rate=float(np.mean(finished)),
        mean_lap_time=float(np.nanmean(times)) if np.any(finished) else float("nan"),
        lap_times=times,
        clearances=lap["clearance"],
        gates=lap["gates"],
        laps=laps,
        statuses=lap["status"],
        crossed=lap["crossed"],
        hover_thrust=lap["hover_thrust"],
    )


def record_agent(
    agent: Agent,
    course: Course,
    out: str | Path,
    n: int = RECORDED_LAPS,
    seed: int = 0,
    build: Recipe | None = None,
    **env_kwargs: Any,
) -> Path:
    """Fly an agent on a course as a training's evaluation does and record it
    (`save_recording`): the mean action's lap and n with the policy's noise, or,
    when the realism draws (sensors, randomised drones), the mean action on n
    drawn drones; `build`, the drone's parts, to draw it (`Drone.build`).
    Returns the recording's path."""
    realism = env_kwargs.get("realism", IDEAL)
    if realism.randomization is None and realism.sensors is None:
        result: Any = evaluate(agent, course, n, seed, True, **env_kwargs)
    else:
        result = evaluate_drawn(agent, course, n, seed, True, **env_kwargs)
    stop = env_kwargs.get("stop")
    info = {"replay": True, "flown_in": realism_label(realism, stop)}
    shape = drone_shape(env_kwargs.get("profile", IRIS_DRONE.profile), build)
    return save_recording(out, agent, (course,), result.laps, shape, info)


def _rank(result: Evaluation, margin: float = 0.0) -> tuple[float, float]:
    """Higher is better: a finished lap that keeps `margin` from everything
    beats one that does not, which beats any unfinished lap; then a faster lap
    a slower one; between unfinished laps, more gates."""
    if result.finished:
        kept = result.clearance >= margin
        return (2.0 if kept else 1.0, -result.lap_time)
    return (0.0, float(result.gates))


def _drawn_rank(drawn: DrawnEvaluation) -> tuple[float, float, float]:
    """Higher is better, for drones drawn from the randomisation: the share that
    finishes, then the faster mean lap; when none finishes (all laps -inf),
    more gates on average. Without the gates every unfinished agent ties with
    the first one judged, which then stays the best however far later ones
    fly (phase 12: the first trainings in the randomised lab kept agents of
    1-2 M steps out of 20 M)."""
    lap = drawn.mean_lap_time
    return (
        drawn.success_rate,
        -lap if np.isfinite(lap) else -np.inf,
        float(np.mean(drawn.gates)),
    )


def _better(new: Evaluation, old: Evaluation | None, margin: float = 0.0) -> bool:
    return old is None or _rank(new, margin) > _rank(old, margin)


@dataclass
class CourseSetEvaluation:
    """How an agent's mean action flies a set of courses.

    finished: how many of the laps finished; lap_times (courses,) nan where not.
    gates: gates passed on each course; clearances: closest approach on each.
    laps: with `record`, the lap on each course (its `course` the index).
    """

    finished: int
    lap_times: np.ndarray
    gates: np.ndarray
    clearances: np.ndarray
    laps: tuple[Lap, ...] = field(default=(), repr=False)

    @property
    def success_rate(self) -> float:
        return self.finished / len(self.lap_times)

    @property
    def mean_lap_time(self) -> float:
        done = np.isfinite(self.lap_times)
        return float(np.mean(self.lap_times[done])) if np.any(done) else float("nan")


def evaluate_courses(
    agent: Agent, courses: Sequence[Course], record: bool = False, **env_kwargs: Any
) -> CourseSetEvaluation:
    """The deterministic policy's lap on each course (kept with `record`)."""
    laps = [fly(agent, CourseEnv(c, n=1, **env_kwargs), record=record) for c in courses]
    recorded: tuple[Lap, ...] = ()
    if record:
        recorded = tuple(
            laps_from_flight(lap, [0], [course.name], course=i)[0]
            for i, (lap, course) in enumerate(zip(laps, courses, strict=True))
        )
    return CourseSetEvaluation(
        finished=sum(int(lap["status"][0] == FINISHED) for lap in laps),
        lap_times=np.array([lap["lap_time"][0] for lap in laps]),
        gates=np.array([lap["gates"][0] for lap in laps]),
        clearances=np.array([lap["clearance"][0] for lap in laps]),
        laps=recorded,
    )


def _plain(value: Any) -> Any:
    """A value of a log row or an agent's info as JSON knows it (NumPy numbers
    as Python ones, nan as None)."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def save_recording(
    out: str | Path,
    agent: Agent,
    courses: Sequence[Course],
    laps: Sequence[Lap],
    shape: DroneShape,
    info: dict[str, Any] | None = None,
    paths: Sequence[np.ndarray | None] = (),
) -> Path:
    """Write laps flown by `agent` as `out/laps/<steps>.json`, and the agent as
    `out/agents/<steps>.npz` (`<steps>` its `info["steps"]`, 12 digits), so the
    recording's laps can be flown again exactly; `paths`, the planned path on
    each course (phase 17). Returns the recording's path."""
    out = Path(out)
    steps = int(agent.info.get("steps", 0))
    name = f"{steps:012d}"
    (out / AGENTS_FOLDER).mkdir(parents=True, exist_ok=True)
    agent.save(out / AGENTS_FOLDER / f"{name}.npz")
    # The agent's world stays in its own file (its course and drone are the
    # recording's too).
    details = {
        k: _plain(v)
        for k, v in {**agent.info, **(info or {})}.items()
        if k != WORLD_KEY
    }
    recording = Recording(
        steps, tuple(courses), shape, tuple(laps), details, tuple(paths)
    )
    return write_recording(out / LAPS_FOLDER, name, recording)


Judge = Callable[[Agent], tuple[tuple[float, ...], dict[str, Any], Any]]


def run_training(
    env: Any,
    total_steps: int,
    out: str | Path,
    judge: Judge,
    seed: int = 0,
    settings: PPOSettings | None = None,
    evaluate_every: int = 10,
    agent: Agent | None = None,
    info: dict[str, Any] | None = None,
    report: Callable[[dict[str, Any]], None] | None = None,
    courses: Sequence[Course] = (),
    shape: DroneShape | None = None,
    judge_initial: bool = False,
    paths: Sequence[np.ndarray | None] = (),
) -> tuple[Agent, Any]:
    """Train an agent on any environment with CourseEnv's shape. Every
    `evaluate_every` updates `judge(agent)` gives (a rank, higher is better; the
    log's eval_ fields; a result): the agent with the highest rank so far is
    saved as `out/best.npz`, the latest as `out/last.npz` (their `info["steps"]`
    counts the steps the agent was trained for, those of an `agent` given to
    continue included). Writes `out/log.csv`
    and calls `report(row)` after every update. When the judge's result has
    recorded laps (`laps`, flown on `courses` by a drone of this `shape`), they
    are written with the agent (`save_recording`). Returns the best agent and
    its result. Also judge the last update, and with `judge_initial`, the
    incoming policy before any updates (iteration zero in the log and recordings).
    The recordings keep `paths` (phase 17: the planned path on each course)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ppo = PPO(
        env, settings, seed, agent, episode_info=("status", "lap_time", "crossed")
    )
    info = {**(info or {}), "seed": seed}
    if ppo.settings.freeze_normalizer:
        info["freeze_normalizer"] = True
    # The steps an agent has been trained for, counting those it brought with it
    # (a second stage starts from the first stage's agent).
    trained = int(agent.info.get("steps", 0)) if agent is not None else 0
    best_rank: tuple[float, ...] | None = None
    best_result: Any = None
    best_agent = ppo.agent
    lap_times: list[float] = []

    def assess(iteration: int) -> dict[str, Any]:
        nonlocal best_rank, best_result, best_agent
        ppo.agent.info = {**info, "steps": trained + ppo.steps}
        rank, fields, result = judge(ppo.agent)
        laps = getattr(result, "laps", ())
        if laps and courses and shape is not None:
            save_recording(
                out, ppo.agent, courses, laps, shape,
                {"iteration": iteration, **fields}, paths,
            )  # fmt: skip
        ppo.agent.save(out / "last.npz")
        if best_rank is None or rank > best_rank:
            best_rank, best_result = rank, result
            ppo.agent.save(out / "best.npz")
            best_agent = Agent.load(out / "best.npz")
        return fields

    with open(out / "log.csv", "w", newline="", encoding="ascii") as file:
        writer = csv.DictWriter(file, LOG_COLUMNS)
        writer.writeheader()

        def callback(stats: dict[str, Any]) -> None:
            episodes = stats["episodes"]
            statuses = np.array([e["status"] for e in episodes.infos], dtype=int)
            crossed = np.array([e["crossed"] for e in episodes.infos], dtype=bool)
            laps = [e["lap_time"] for e in episodes.infos if e["status"] == FINISHED]
            lap_times.extend(laps)
            count = len(statuses)
            row: dict[str, Any] = {
                "episodes": count,
                **endings(statuses, crossed),
                "mean_return": np.mean(episodes.returns) if count else np.nan,
                "mean_length": np.mean(episodes.lengths) if count else np.nan,
                "mean_lap_time": np.mean(laps) if laps else np.nan,
                "best_lap_time": min(lap_times) if lap_times else np.nan,
            }
            for key in LOG_COLUMNS:
                if key in stats and key not in row:
                    row[key] = stats[key]
            if stats["iteration"] % evaluate_every == 0 or ppo.steps >= total_steps:
                row.update(assess(stats["iteration"]))
            writer.writerow(
                {
                    key: (f"{value:.6g}" if isinstance(value, float) else value)
                    for key, value in row.items()
                }
            )
            file.flush()
            if report is not None:
                report(row)

        try:
            if judge_initial:
                writer.writerow(
                    {
                        "iteration": 0,
                        "steps": 0,
                        "seconds": 0,
                        "episodes": 0,
                        "finished": 0,
                        "crashed": 0,
                        "timeout": 0,
                        "crashed_after_finish": 0,
                        "timeout_after_finish": 0,
                        **assess(0),
                    }
                )
                file.flush()
            ppo.learn(total_steps, callback)
        finally:
            env.close()
    return best_agent, best_result


def train(
    course: Course,
    total_steps: int,
    out: str | Path,
    n: int = 256,
    seed: int = 0,
    settings: PPOSettings | None = None,
    weights: RewardWeights = TRAINING_WEIGHTS,
    evaluate_every: int = 10,
    agent: Agent | None = None,
    nearest: int = 0,
    margin: float = TRAINING_MARGIN,
    report: Callable[[dict[str, Any]], None] | None = None,
    workers: int = 1,
    realism: Realism = IDEAL,
    stop: StopAfterFinish | None = None,
    judged_by: int = 64,
    record: bool = True,
    drone: Drone | None = None,
    judge_initial: bool = False,
    path: np.ndarray | None = None,
) -> tuple[Agent, Evaluation | DrawnEvaluation | None]:
    """Train an agent on one course for `total_steps` environment steps with n drones
    (split over `workers` processes, n / workers each; the same training with
    any number of workers), seeing the `nearest` surfaces around them (0: none),
    every sphere of their hitbox `margin` larger; the best agent is the one
    whose mean action flies the fastest lap, preferring laps that keep the
    margin (judged on the course as it is; see `run_training`). Returns the best
    agent and its evaluation. With `judge_initial`, the starting agent also
    competes for best.npz before any PPO updates.

    With a `realism` (phase 12) the drones fly with its effects, and with a
    `stop` they must stop after the finish. When the realism draws (sensors'
    noise or randomised drones), the best agent is the one whose mean action
    flies the most of `judged_by` drawn drones, then the fastest, and while
    none finishes the one that passes the most gates (`_drawn_rank`;
    `evaluate_drawn`, seeded: every evaluation flies the same drones).

    With `record` (the default) every evaluation's laps are kept with the agent
    that flew them (`out/laps/`, `out/agents/`; see the module): the mean
    action's lap and 8 noisy ones, or the first 8 drawn drones.

    The policies of phase 11 are trained in two stages (`examples.train_course`):
    without the margin first (with it from the start, crashes are so frequent
    that the policy learns to wait until the time limit), then with it, starting
    from the first stage's agent.

    The drone is the Iris unless one is given (`drone`, phase 15: a drone
    file; the realism is flown as given, `world.realism_for` makes one with
    the drone's ranges and PX4). Every agent keeps the world it was trained in
    (`world.world_info`: the course, the drone, the realism, the stop, the
    surroundings), so it can be flown again in it (`world.world_of`).

    `path` (phase 17): the path the agent was taught to follow (the
    automatic teacher's, `CoursePath.polyline`), kept in the recordings for
    the viewer to draw."""

    drone = IRIS_DRONE if drone is None else drone
    effects = {
        "nearest": nearest,
        "realism": realism,
        "stop": stop,
        "profile": drone.profile,
    }

    def judge(candidate: Agent):
        if realism.randomization is None and realism.sensors is None:
            result = evaluate(candidate, course, 16, seed, record, **effects)
            fields = {
                "eval_status": result.status,
                "eval_lap_time": result.lap_time,
                "eval_gates": result.gates,
            }
            return _rank(result, margin), fields, result
        # Drawn drones: the share the mean action flies, how fast, the gates.
        drawn = evaluate_drawn(candidate, course, judged_by, seed, record, **effects)
        lap = drawn.mean_lap_time
        fields = {
            "eval_status": f"{round(drawn.success_rate * judged_by)}/{judged_by}",
            "eval_lap_time": lap,
            "eval_gates": float(np.mean(drawn.gates)),
        }
        return _drawn_rank(drawn), fields, drawn

    if workers < 1 or n % workers != 0:
        raise ValueError("workers must be >= 1 and divide n")
    env = make_parallel(
        CourseEnvPart(course, n // workers, weights=weights, margin=margin, **effects),
        workers,
    )
    info = {
        "course": course.name,
        "drone": drone.name,
        "drones": n,
        "nearest": nearest,
        "realism": realism_label(realism, stop),
        "stop": stop is not None,
        "hover_thrust": realism.hover_thrust_error is not None,
        **world_info(World(course, drone, realism, stop, nearest)),
    }
    return run_training(
        env, total_steps, out, judge, seed, settings, evaluate_every, agent, info,
        report, (course,), drone_shape(drone.profile, drone.build),
        judge_initial=judge_initial, paths=() if path is None else (path,),
    )  # fmt: skip


VALIDATION_SEED = 1000  # the courses a training on random courses is judged on
TEST_SEED = 2000  # the courses a trained agent is measured on (never trained on)


def random_courses(count: int, seed: int, ranges: Any = None) -> list[Course]:
    """`count` random courses drawn from one seeded generator."""
    from jineta.picadero.courses import random_course

    rng = np.random.default_rng(seed)
    return [
        random_course(rng, ranges, name=f"Random course {seed}-{i}")
        for i in range(count)
    ]


def train_random(
    total_steps: int,
    out: str | Path,
    k: int = 4,
    n: int = 64,
    renew_every: int = 500,
    nearest: int = 4,
    seed: int = 0,
    settings: PPOSettings | None = None,
    weights: RewardWeights = TRAINING_WEIGHTS,
    ranges: Any = None,
    validation: int = 8,
    evaluate_every: int = 10,
    agent: Agent | None = None,
    margin: float = TRAINING_MARGIN,
    report: Callable[[dict[str, Any]], None] | None = None,
    workers: int = 1,
    record: bool = True,
    drone: Drone | None = None,
) -> tuple[Agent, CourseSetEvaluation | None]:
    """Train an agent on random courses: k at once (split over `workers`
    processes, k / workers each, each process drawing its own courses), n
    drones each, each course
    replaced by a new one every `renew_every` steps, the drones seeing the
    `nearest` surfaces around them. The best agent is the one whose mean action
    finishes the most of `validation` fixed courses (`VALIDATION_SEED`), and
    among those the fastest on average. Returns it and its evaluation. With
    `record` (the default) every evaluation's laps (one on each validation
    course) are kept with the agent that flew them. The drone is the Iris
    unless one is given (`drone`, phase 15)."""
    from functools import partial

    from jineta.picadero.courses import random_course

    if workers < 1 or k % workers != 0:
        raise ValueError("workers must be >= 1 and divide k")
    validation_courses = random_courses(validation, VALIDATION_SEED, ranges)
    drone = IRIS_DRONE if drone is None else drone

    def judge(candidate: Agent):
        result = evaluate_courses(
            candidate, validation_courses, record, nearest=nearest,
            profile=drone.profile,
        )  # fmt: skip
        lap = result.mean_lap_time
        fields = {
            "eval_status": f"{result.finished}/{validation} finished",
            "eval_lap_time": lap,
            "eval_gates": int(np.sum(result.gates)),
        }
        rank = (float(result.finished), -lap if np.isfinite(lap) else 0.0)
        return rank, fields, result

    env = make_parallel(
        CourseSetEnvPart(
            partial(random_course, ranges=ranges),
            k // workers,
            n,
            renew_every,
            weights=weights,
            nearest=nearest,
            margin=margin,
            profile=drone.profile,
        ),
        workers,
    )
    info = {
        "course": "random",
        "drone": drone.name,
        "drones": k * n,
        "nearest": nearest,
        **world_info(World(None, drone, nearest=nearest)),
    }
    return run_training(
        env, total_steps, out, judge, seed, settings, evaluate_every, agent, info,
        report, validation_courses, drone_shape(drone.profile, drone.build),
    )  # fmt: skip
