"""python -m taller: make and check course and drone files (phase 15).

    python -m taller check courses/first_course.yaml drones/x500.yaml
    python -m taller new course courses/warehouse.yaml
    python -m taller new drone drones/my_quad.yaml

`check` exits with 1 when something is wrong (so a script can stop on it);
`new` never writes over a file.
"""

import argparse
import sys
from pathlib import Path

from taller.check import check, template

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
    args = parser.parse_args(argv)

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
