"""python -m taller: make and check course and drone files (phase 15), and
train a policy from them (phase 17).

    python -m taller check courses/first_course.yaml drones/x500.yaml
    python -m taller new course courses/warehouse.yaml
    python -m taller new drone drones/my_quad.yaml
    python -m taller train courses/first_course.yaml drones/x500.yaml
    python -m taller library

`check` exits with 1 when something is wrong (so a script can stop on it);
`new` never writes over a file; `train` (`taller.train`) checks the files,
plans, learns from the automatic teacher and measures, or says why not;
`library` (phase 23) compares the drones that come with Jineta.
"""

import argparse
import math
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

from jineta.picadero.teacher import DEMONSTRATORS
from taller import train
from taller.check import check, template
from taller.library import table
from taller.results import PRESETS
from taller.train import SWARM

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m taller", description=__doc__.splitlines()[0]
    )
    commands = parser.add_subparsers(dest="command", required=True)
    checking = commands.add_parser("check", help="read and check files")
    checking.add_argument("files", nargs="+", type=Path, help="course and drone files")
    making = commands.add_parser("new", help="write a template to change")
    making.add_argument("kind", choices=("course", "drone"))
    making.add_argument("file", type=Path)
    training = commands.add_parser(
        "train", help="from a course and a drone file to a policy that flies them"
    )
    training.add_argument("course", type=Path, help="a course file")
    training.add_argument("drone", type=Path, help="a drone file")
    budget = training.add_mutually_exclusive_group()
    budget.add_argument("--steps", type=float, help="custom PPO steps after imitation")
    budget.add_argument("--preset", choices=list(PRESETS), default="Standard")
    training.add_argument("--workers", type=int, help="processes (automatic: up to 4)")
    training.add_argument(
        "--swarm", type=int, default=SWARM, help="drawn drones recorded to watch"
    )
    training.add_argument("--seed", type=int, default=0)
    training.add_argument("--out", type=Path, help="default runs/<drone>_<course>")
    training.add_argument(
        "--overwrite",
        action="store_true",
        help="replace a completed run and keep a backup",
    )
    training.add_argument(
        "--no-thrust",
        action="store_true",
        help="the policy does not see its drone's thrust: every drone flies the "
        "weakest one's lap (as before phase 20)",
    )
    commands.add_parser("library", help="compare the drones that come with Jineta")
    args = parser.parse_args(argv)

    if args.command == "library":
        print(table())
        return 0
    if args.command == "train":
        if args.steps is None:
            args.steps = PRESETS[args.preset]
        if args.seed < 0:
            parser.error("--seed must be non-negative")
        if not math.isfinite(args.steps) or args.steps < 1 or args.swarm < 0:
            parser.error("--steps must be >= 1 and --swarm >= 0")
        if args.workers is not None and (
            args.workers < 1 or DEMONSTRATORS % args.workers
        ):
            parser.error(
                f"--workers must divide {DEMONSTRATORS}: 1, 2, 3, 4, 6, 8, ..."
            )
        extras = {}
        if args.overwrite:
            extras["overwrite"] = True
        if args.no_thrust:
            extras["thrust"] = False
        return train.run(
            args.course, args.drone, args.out, int(args.steps), args.workers,
            args.swarm, args.seed, **extras,
        )  # fmt: skip
    if args.command == "check":
        lines, ok = check(args.files)
        print("\n".join(lines))
        print("All is well." if ok else "Something is wrong: see the errors above.")
        return 0 if ok else 1
    if args.file.exists():
        print(f"{args.file} already exists: nothing written")
        return 1
    name = args.file.stem.replace("_", " ").capitalize()
    args.file.parent.mkdir(parents=True, exist_ok=True)
    args.file.write_text(template(args.kind, ROOT, name), encoding="utf-8")
    print(f"Wrote {args.file} ({args.kind} '{name}'). Change it, then:")
    print(f"  python -m taller check {args.file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
