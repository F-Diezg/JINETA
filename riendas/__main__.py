"""python -m riendas: fly a trained policy through PX4 over MAVLink, and record it.

    python -m riendas                         phase 11's policy, the first course,
                                              PX4 SITL's companion link
    python -m riendas --agent runs/x/margin/best.npz --out runs/riendas

The agent flies its own world (phase 15: its course and its drone, whose
profile judges the lap and turns its thrust into PX4's; an agent from before
keeps no course and flies the first course, on the Iris); `--course` flies it
on another. The stand-in plays the same world with `python -m riendas.standin
--agent <the same agent>`.

PX4 (SITL, or the stand-in `python -m riendas.standin` in another window)
must be running and sending to the address given (`--connection`, pymavlink's
form; PX4 SITL sends to UDP 14540). The flight: PX4's estimate, a second of
setpoints, offboard mode, arming, the lap, and the end the pilot says (Hold,
Land or the motors stopped). The lap is written as a recording in a new folder
under `--out`, so the viewer shows it: `python -m tribuna <that folder>`.
"""

import argparse
import time
from pathlib import Path

from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.picadero.recording import drone_shape
from jineta.picadero.training import save_recording
from jineta.picadero.world import WORLD_KEY, World, world_of
from riendas.mavlink import SITL_CONNECTION, Link, OffboardError, OffboardFlight
from riendas.pilot import Pilot

FIRST_COURSE = "courses/first_course.yaml"


def agent_world(agent: Agent, course: str | None = None) -> World:
    """The world an agent flies through PX4: its own, on `course` if given;
    an agent from before phase 15 keeps no course: the first course."""
    if course is None and WORLD_KEY not in agent.info:
        course = FIRST_COURSE
    world = world_of(agent, None if course is None else load_course(Path(course)))
    if world.course is None:
        raise SystemExit("the agent was trained on random courses: give --course")
    return world


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--agent", default="policies/first_course.npz")
    parser.add_argument("--course", help="a course file (default: the agent's)")
    parser.add_argument("--connection", default=SITL_CONNECTION)
    parser.add_argument("--out", default="runs/riendas")
    parser.add_argument("--warmup", type=float, default=1.0)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument(
        "--align",
        action="store_true",
        help="put PX4's frame on the course's at the start (for SITL)",
    )
    args = parser.parse_args()

    agent = Agent.load(args.agent)
    world = agent_world(agent, args.course)
    course, profile = world.course, world.drone.profile
    print(f"{world.drone.name} on {course.name}")
    pilot = Pilot(agent, course, profile)
    link = Link(args.connection)
    flight = OffboardFlight(
        link, pilot, warmup=args.warmup, timeout=args.timeout, align=args.align
    )
    print(f"Waiting for PX4 on {args.connection} ...")
    try:
        flight.run()
    except OffboardError as error:
        print(f"Not flown: {error}")
        return
    except KeyboardInterrupt:
        pilot.abort("stopped by the operator (Ctrl+C)")
        flight.end(pilot.ending)
    finally:
        for line in flight.log:
            print(" ", line)
        for text in link.texts:
            print("  PX4:", text)
        link.close()
    if not pilot.times:
        return
    lap = pilot.lap("riendas")
    out = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    path = save_recording(
        out,
        agent,
        (course,),
        [lap],
        drone_shape(profile),
        {
            "flown_by": "riendas",
            "connection": args.connection,
            "aligned_at_start": args.align,
            "pilot_status": pilot.status,
            "pilot_reason": pilot.reason,
        },
    )
    time_text = f" in {pilot.lap_time:.3f} s" if pilot.status == "finished" else ""
    print(f"Lap {pilot.status}{time_text}: {pilot.reason}")
    print(f"Closest approach {pilot.clearance:.3f} m; recorded in {path}")
    print(f"Watch it: python -m tribuna {out}")


if __name__ == "__main__":
    main()
