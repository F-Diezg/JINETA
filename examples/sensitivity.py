"""Which drawn drones a policy fails: its success by each randomised number
(loose end 46, phase 14b).

    python -m examples.sensitivity --agent runs/realism_course2/margin/best.npz
    python -m examples.sensitivity --agent policies/first_course.npz --px4-loop
    python -m examples.sensitivity --baseline --drones 1024

The mean action flies n drones of the agent's randomised lab (phase 15: the
one it was trained in, on its course and drone; an agent from before keeps
its lab's label and flies the first course on the Iris; one trained without
draws flies `RANDOMISED_LAB`), or of `RANDOMISED_PX4_LAB` with `--px4-loop`
(with the agent's drone's own ranges and PX4), each drawn as training draws them,
once each. For every number drawn (mass, inertia, thrust, ... latency, the
rate loop's K) and for the thrust-to-weight ratio they make together, the
drones are split into thirds by that number, and the share of each third
that finishes is printed: a number the policy cannot cope with shows as a
third that rarely finishes. One evaluation, no new flights per number: the
numbers are drawn together, so a third is an average over the others (1024
drones give each third ~340, about +-3 percentage points by chance alone).
"""

import argparse
from dataclasses import replace
from typing import Any

import numpy as np

from examples.iris_course import COURSE_FILE
from examples.train_realism import BASELINE, MEASURE_SEED
from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.profiles import IRIS
from jineta.picadero.baseline import BaselineAgent
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.realism import RANDOMISED_LAB, RANDOMISED_PX4_LAB, Realism
from jineta.picadero.training import fly
from jineta.picadero.world import WORLD_KEY, World, realism_for, realism_label, world_of


def drawn_drones(
    realism: Realism, seed: int, n: int, params: MultirotorParams = IRIS
) -> dict[str, np.ndarray]:  # params: the drone's own (phase 15)
    """The factors (n,) on the profile's numbers that an environment reset
    with `seed` draws for its n drones (its first draws, in its order:
    `Randomization.draw`, then the rate loop's K over PX4's loop), the
    latencies [s], and the thrust-to-weight ratio of each drone."""
    randomization = realism.randomization
    if randomization is None:
        raise ValueError("the realism draws no drones")
    rng = np.random.default_rng(seed)
    values, latency = randomization.draw(params, rng, n)
    factors = {
        "mass": values["mass"] / params.mass,
        "inertia": values["inertia"][:, 0, 0] / params.inertia[0, 0],
        "thrust": values["thrust_coefficient"] / params.thrust_coefficient,
        "max rotor speed": values["max_rotor_speed"] / params.max_rotor_speed,
        "moment constant": values["moment_constant"] / params.moment_constant,
        "rotor drag": values["rotor_drag_coefficient"] / params.rotor_drag_coefficient,
        "body drag": values["body_drag_area"][:, 0] / params.body_drag_area[0],
        "motor lag": values["motor_time_constant_up"] / params.motor_time_constant_up,
        "latency [ms]": 1000.0 * latency,
    }
    if realism.autopilot is not None:
        factors["rate loop K"] = randomization.draw_rate_loop(rng, n)
    thrust = (
        len(params.rotors)
        * values["thrust_coefficient"]
        * values["max_rotor_speed"] ** 2
    )
    factors["thrust / weight"] = thrust / (values["mass"] * GRAVITY)
    return factors


def success_by_thirds(
    values: np.ndarray, finished: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The drones split into thirds by `values`: the thirds' edges (4,) and the
    share of each third that finished (3,)."""
    edges = np.quantile(values, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    third = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, 2)
    shares = np.array([np.mean(finished[third == k]) for k in range(3)])
    return edges, shares


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", default="policies/first_course.npz")
    parser.add_argument("--baseline", action="store_true", help="the baseline")
    parser.add_argument("--px4-loop", action="store_true", help="PX4's rate loop")
    parser.add_argument("--drones", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=MEASURE_SEED)
    parser.add_argument("--course", help="a course file (default: the agent's)")
    parser.add_argument("--drone", help="a drone file (default: the agent's)")
    args = parser.parse_args(argv)

    # The lab: the agent's own when it was trained in one that draws drones;
    # otherwise (or with --px4-loop) a preset, with the drone's own ranges and
    # PX4 when the drone comes from a file (an agent of phase 15, or --drone).
    if args.baseline:
        world = World(load_course(args.course or COURSE_FILE))
        own = None
    else:
        loaded = Agent.load(args.agent)
        course = args.course or (None if WORLD_KEY in loaded.info else COURSE_FILE)
        world = world_of(loaded, None if course is None else load_course(course))
        if world.course is None:
            parser.error("the agent was trained on random courses: give --course")
        own = world.realism if world.realism.randomization is not None else None
    if args.drone:
        world = replace(world, drone=load_drone(args.drone))
    from_file = args.drone is not None or (
        not args.baseline and WORLD_KEY in loaded.info
    )
    if own is not None and not args.px4_loop and not args.drone:
        realism = own
    else:
        realism = RANDOMISED_PX4_LAB if args.px4_loop else RANDOMISED_LAB
        if from_file:
            realism = realism_for(world.drone, realism)
    world = replace(world, realism=realism)
    env = CourseEnv(world.course, n=args.drones, **world.env_kwargs())
    if args.baseline:
        agent: Any = BaselineAgent(env, BASELINE)
        label = "the classical baseline (no stop)"
    else:
        agent, label = loaded, args.agent
    lap = fly(agent, env, seed=args.seed)
    finished = lap["status"] == FINISHED
    loop = "PX4's" if realism.autopilot is not None else "Jineta's"
    print(
        f"{label}, {world.drone.name}, {loop} rate loop: "
        f"{100 * np.mean(finished):.1f} % of {args.drones} drawn drones finish"
    )
    print(f"  in: {realism_label(realism, world.stop)}")
    print(f"  {'number':16s} {'thirds (edges)':32s} finished in each third")
    params = world.drone.profile.params
    for name, values in drawn_drones(realism, args.seed, args.drones, params).items():
        edges, shares = success_by_thirds(values, finished)
        cuts = " | ".join(f"{e:.3g}" for e in edges)
        rates = "  ".join(f"{100 * s:5.1f} %" for s in shares)
        print(f"  {name:16s} {cuts:32s} {rates}")


if __name__ == "__main__":
    main()
