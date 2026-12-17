"""Which drawn drones a policy fails: its success by each randomised number
(loose end 46, phase 14b).

    python -m examples.sensitivity --agent runs/realism_course2/margin/best.npz
    python -m examples.sensitivity --agent policies/first_course.npz --px4-loop
    python -m examples.sensitivity --baseline --drones 1024

The mean action flies n drones of the randomised lab (`RANDOMISED_LAB`, or
`RANDOMISED_PX4_LAB` with `--px4-loop`), each drawn as training draws them,
once each. For every number drawn (mass, inertia, thrust, ... latency, the
rate loop's K) and for the thrust-to-weight ratio they make together, the
drones are split into thirds by that number, and the share of each third
that finishes is printed: a number the policy cannot cope with shows as a
third that rarely finishes. One evaluation, no new flights per number: the
numbers are drawn together, so a third is an average over the others (1024
drones give each third ~340, about +-3 percentage points by chance alone).
"""

import argparse

import numpy as np

from examples.iris_course import COURSE_FILE
from examples.train_realism import BASELINE, MEASURE_SEED, STOP
from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.profiles import IRIS
from jineta.picadero.baseline import BaselineAgent
from jineta.picadero.env import CourseEnv
from jineta.picadero.realism import RANDOMISED_LAB, RANDOMISED_PX4_LAB, Realism
from jineta.picadero.training import fly


def drawn_drones(
    realism: Realism, seed: int, n: int, params: MultirotorParams = IRIS
) -> dict[str, np.ndarray]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", default="policies/first_course.npz")
    parser.add_argument("--baseline", action="store_true", help="the baseline")
    parser.add_argument("--px4-loop", action="store_true", help="PX4's rate loop")
    parser.add_argument("--drones", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=MEASURE_SEED)
    args = parser.parse_args()

    course = load_course(COURSE_FILE)
    realism = RANDOMISED_PX4_LAB if args.px4_loop else RANDOMISED_LAB
    if args.baseline:
        env = CourseEnv(course, n=args.drones, realism=realism)
        agent = BaselineAgent(env, BASELINE)
        label = "the classical baseline (no stop)"
    else:
        loaded = Agent.load(args.agent)
        env = CourseEnv(
            course,
            n=args.drones,
            realism=realism,
            nearest=int(loaded.info.get("nearest", 0)),
            stop=STOP if loaded.info.get("stop") else None,
        )
        agent, label = loaded, args.agent
    lap = fly(agent, env, seed=args.seed)
    finished = lap["status"] == FINISHED
    loop = "PX4's" if args.px4_loop else "Jineta's"
    print(
        f"{label}, {loop} rate loop: {100 * np.mean(finished):.1f} % of "
        f"{args.drones} drawn drones finish"
    )
    print(f"  {'number':16s} {'thirds (edges)':32s} finished in each third")
    for name, values in drawn_drones(realism, args.seed, args.drones).items():
        edges, shares = success_by_thirds(values, finished)
        cuts = " | ".join(f"{e:.3g}" for e in edges)
        rates = "  ".join(f"{100 * s:5.1f} %" for s in shares)
        print(f"  {name:16s} {cuts:32s} {rates}")


if __name__ == "__main__":
    main()
