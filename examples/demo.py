"""The demo video (phase 17): what phase 16 makes true, filmed in the viewer.

    python -m examples.demo --out docs/demo   # jineta_demo.mp4 and .gif there
    python -m examples.demo --quick           # 2 pictures a second, to look

A drone file and a course file in, a policy that flies them out: the X500's
file and the first course; the automatic teacher's path planned from them
(the preview), the teacher flying 256 drawn X500s it never planned for, then
the policy that copied it and that PPO refined (`policies/teacher_x500_first
.npz`: `train_realism --teacher`, 2.95 M steps on the author's computer,
phase 16) on the same drones; then a random course nobody designed
(`policies/teacher_x500_random.npz`, the survey's) and the Iris on the first
course (`policies/teacher_iris_first.npz`). Every number on the screen is
measured here, as the film is made, on the 256 drawn drones `train_realism`
measures on (seed 12345); 64 of them are shown.

Filming needs Playwright (`pip install playwright`), Chrome or Edge, and
ffmpeg (`tribuna.film`); `--browser` gives the browser's executable.
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

from jineta.campo.course import Course
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.env import CourseEnv
from jineta.picadero.plan import plan_path
from jineta.picadero.recording import Recording, drone_shape, laps_from_flight
from jineta.picadero.schedule import Budget, teacher_schedule
from jineta.picadero.teacher import MEASURE_SEED, AutoTeacher
from jineta.picadero.training import evaluate_drawn, fly
from jineta.picadero.world import World, world_of
from tribuna.film import Key, Shot, encode, film, gif, orbit
from tribuna.geometry import overview_camera
from tribuna.preview import preview

MEASURED = 256  # drawn drones measured (train_realism's)
SHOWN = 64  # of them, flown on the screen
FIRST = "policies/teacher_x500_first.npz"
RANDOM = "policies/teacher_x500_random.npz"
IRIS = "policies/teacher_iris_first.npz"
REPO = "github.com/F-Diezg/JINETA"


def camera(course: Course, seconds: float, turn: float = 30.0, near: float = 0.47):
    """Keys turning `turn` degrees round the room's middle in `seconds`, from
    the viewer's own view of the room brought `near` times as close."""
    position, focus, _ = overview_camera(course.room)
    offset = position - focus
    across = float(np.hypot(offset[0], offset[1]))
    bearing = float(np.degrees(np.arctan2(offset[1], offset[0])))
    return orbit(
        focus, near * across, -near * offset[2], bearing - turn / 2,
        bearing + turn / 2, seconds,
    )  # fmt: skip


def chase(lap, seconds: float, behind: float = 2.5, above: float = 4.5) -> list[Key]:
    """Keys following a lap from behind and above it (two a second), looking
    at the drone: where the lap is at each moment (its own clock: the shot
    plays it from its start, in real time)."""
    times, points = np.asarray(lap.times), np.asarray(lap.positions)
    keys = []
    for k in range(int(2 * seconds) + 1):
        t = k / 2
        here = np.array([np.interp(t, times, points[:, i]) for i in range(3)])
        later = np.array([np.interp(t + 0.4, times, points[:, i]) for i in range(3)])
        heading = later - here
        heading[2] = 0.0
        size = np.linalg.norm(heading)
        heading = heading / size if size > 1e-3 else np.array([1.0, 0.0, 0.0])
        position = here - behind * heading + np.array([0.0, 0.0, -above])
        keys.append(Key(t, tuple(position), tuple(here)))
    return keys


def course_words(course: Course) -> str:
    name = course.name.lower()
    return f"a {name}" if name.startswith("random") else f"the {name}"


def shares(status: np.ndarray, times: np.ndarray) -> tuple[float, float]:
    done = status == FINISHED
    return 100 * float(np.mean(done)), float(np.mean(times[done]))


def teacher_flight(world: World) -> tuple[Recording, float, float, float]:
    """The teacher on the measured drones: its recording (the first SHOWN),
    the share that finishes and stops, their mean lap, its schedule's."""
    env = CourseEnv(world.course, n=MEASURED, **world.env_kwargs())
    teacher = AutoTeacher(env)
    lap = fly(teacher, env, seed=MEASURE_SEED, record=True)
    share, mean = shares(lap["status"], lap["lap_time"])
    keep = range(SHOWN)
    laps = laps_from_flight(lap, keep, [f"drawn drone {i + 1}" for i in keep])
    path = teacher.schedule.plan.polyline()
    recording = Recording(
        0, (world.course,), drone_shape(world.drone.profile, world.drone.build),
        tuple(laps), {"teacher": True}, (path,),
    )  # fmt: skip
    return recording, share, mean, teacher.schedule.finish_time


def policy_flight(agent: Agent, world: World, path) -> tuple[Recording, float, float]:
    """The policy on the same drones: its recording, share and mean lap."""
    result = evaluate_drawn(
        agent, world.course, MEASURED, MEASURE_SEED, record=True, keep=SHOWN,
        **world.env_kwargs(),
    )  # fmt: skip
    share, mean = shares(result.statuses, result.lap_times)
    recording = Recording(
        int(agent.info.get("steps", 0)), (world.course,),
        drone_shape(world.drone.profile, world.drone.build), result.laps,
        {"swarm": True}, (path,),
    )  # fmt: skip
    return recording, share, mean


def shots() -> list[Shot]:
    """The film's shots, every number measured now."""
    first = Agent.load(FIRST)
    world = world_of(first)
    course, drone = world.course, world.drone
    shown = preview(course, drone)
    schedule = teacher_schedule(plan_path(course, drone.profile), Budget.of(drone))
    teacher, teacher_share, _, _ = teacher_flight(world)
    path = teacher.paths[0]
    policy, policy_share, policy_lap = policy_flight(first, world, path)
    lap_end = max(lap.duration for lap in policy.laps)
    out = [
        Shot(
            4.5,
            card=(
                "JINETA",
                "A realistic simulator to train drones for indoor flight.",
                "A drone file and a course file in, a policy that flies them out.",
            ),
        ),
        Shot(
            5.5,
            card=(
                "Two files",
                f"courses/first_course.yaml: a room, {len(course.gates)} gates, "
                f"{len(course.obstacles)} obstacles",
                f"drones/x500.yaml: the Holybro {drone.name}, PX4's numbers and "
                "the ranges a real one can be held to",
                "python -m taller train courses/first_course.yaml drones/x500.yaml",
            ),
        ),
        Shot(
            7.0,
            shown,
            camera(course, 7.0, turn=40.0),
            "The automatic teacher plans a path clear of everything by the "
            f"drone's reach, timed for the weakest {drone.name} its file can "
            f"draw: {schedule.finish_time:.2f} s. Nothing tuned by hand.",
        ),
        Shot(
            lap_end + 0.8,
            teacher,
            camera(course, lap_end + 0.8),
            f"The teacher flies {MEASURED} drawn {drone.name}s it never planned "
            "for (mass, thrust, drag, motor lag, latency, PX4's rate loop): "
            f"{teacher_share:.1f} % finish and stop",
        ),
        Shot(
            lap_end + 0.8,
            policy,
            camera(course, lap_end + 0.8, turn=-30.0),
            "A neural network copies it and PPO refines it, commanding thrust "
            f"and body rates as PX4 takes them: {policy_share:.1f} % finish "
            f"and stop, in {policy_lap:.2f} s on average",
        ),
        Shot(
            8.0,
            policy,
            chase(policy.laps[0], 8.0),
            f"{len(policy.laps)} of them on the screen; the first one followed",
            plan=False,
        ),
    ]
    for file, words in ((RANDOM, "A course nobody designed"), (IRIS, "Another drone")):
        agent = Agent.load(file)
        other = world_of(agent)
        teacher_other, *_ = teacher_flight(other)
        flown, share, lap = policy_flight(agent, other, teacher_other.paths[0])
        seconds = max(x.duration for x in flown.laps) + 0.8
        out.append(
            Shot(
                seconds,
                flown,
                camera(other.course, seconds),
                f"{words}: the {other.drone.name} on {course_words(other.course)}, "
                f"the same recipe: {share:.1f} % of {MEASURED} drawn drones "
                f"finish and stop, in {lap:.2f} s",
            )
        )
    out.append(
        Shot(
            6.0,
            card=(
                "Try it",
                "python -m taller train <course.yaml> <drone.yaml>",
                "python -m tribuna runs/<drone>_<course>",
                f"{REPO}  ·  MIT licence",
            ),
        )
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="docs/demo")
    parser.add_argument("--browser", help="Chrome's or Edge's executable")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--quick", action="store_true", help="2 pictures a second")
    args = parser.parse_args()
    out = Path(args.out)
    frames = out / "frames"
    if frames.exists():
        shutil.rmtree(frames)
    begin = time.perf_counter()
    fps = 2 if args.quick else args.fps
    made = shots()
    pictures = film(made, frames, fps=fps, browser=args.browser)
    video = out / "jineta_demo.mp4"
    encode(frames, video, fps)
    # The README's loop: the policy's shot (the fifth), from the take-off.
    start = sum(shot.seconds for shot in made[:4])
    gif(video, out / "jineta_demo.gif", start, made[4].seconds)
    shutil.rmtree(frames)
    print(f"{len(pictures)} pictures in {(time.perf_counter() - begin) / 60:.1f} min")


if __name__ == "__main__":
    main()
