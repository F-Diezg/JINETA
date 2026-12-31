"""Build an isolated, portable directory on Windows and test before zipping."""

import shutil
import subprocess
import sys
import sysconfig
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def notices():
    """Collect licence texts installed by the runtime wheels and CPython."""
    python = next(
        p
        for p in (
            Path(sys.base_prefix) / "LICENSE.txt",
            Path(sysconfig.get_path("stdlib")) / "LICENSE.txt",
        )
        if p.is_file()
    )
    parts = ["CPython", python.read_text(encoding="utf-8", errors="replace")]
    lines = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    for line in lines:
        name = line.partition("==")[0]
        if not name or name.startswith("#"):
            continue
        try:
            wheel = distribution(name)
        except PackageNotFoundError:
            if sys.platform == "win32":
                raise
            continue
        parts.append(f"## {name} {wheel.version}")
        texts = [
            file
            for file in wheel.files or ()
            if file.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))
            and file.suffix.lower() in ("", ".txt", ".md", ".rst")
        ]
        if not texts:
            parts.append(
                wheel.metadata.get("License")
                or wheel.metadata.get("License-Expression")
                or "See package metadata for terms."
            )
        for file in texts:
            parts.append(file.locate().read_text(encoding="utf-8", errors="replace"))
    return "\n\n".join(parts)


def resources(stage):
    """What the program reads, and the terms of what others made."""
    stage.mkdir(parents=True)
    for folder in ("courses", "drones", "policies", "tribuna/web"):
        if folder == "tribuna/web":
            shutil.copytree(ROOT / folder, stage / folder)
        else:
            (stage / folder).mkdir()
    drones = sorted(path.name for path in (ROOT / "drones").glob("*.yaml"))
    for file in (
        "courses/first_course.yaml",
        *(f"drones/{name}" for name in drones),
        "LICENSE",
        "README.md",
    ):
        shutil.copy2(ROOT / file, stage / file)
    for file in (
        "first_course",
        "px4_course",
        "teacher_iris_first",
        "teacher_x500_first",
        "teacher_x500_random",
        "thrust_iris_first",
        "thrust_x500_first",
    ):
        shutil.copy2(ROOT / f"policies/{file}.npz", stage / "policies")
    folder = stage / "tribuna/models"
    folder.mkdir()
    original = ROOT / "tribuna/models"
    for file in (
        "models.json",
        "x500.glb",
        "LICENSE-x500.txt",
        "iris.glb",
        "LICENSE-iris.txt",
    ):
        shutil.copy2(original / file, folder / file)
    # The library's sheet of its drones is read from its package's folder.
    (stage / "taller").mkdir()
    for file in ("library.yaml", "library_flights.json"):
        shutil.copy2(ROOT / "taller" / file, stage / "taller")
    # The hangar's parts are read from its package's folder (guarnes.catalog).
    folder = stage / "jineta/guarnes"
    folder.mkdir(parents=True)
    for file in ("catalog.yaml", "lipo.json", "LICENSE-setuav.txt"):
        shutil.copy2(ROOT / "jineta/guarnes" / file, folder / file)
    (stage / "THIRD-PARTY.txt").write_text(notices(), encoding="utf-8")


def build():
    """The build never replaces an existing release or user files."""
    import datetime

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    work = ROOT / "build" / stamp
    dist = ROOT / "dist" / stamp
    stage = work / "assets"
    resources(stage)
    dist.mkdir(parents=True)
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--onedir",
        "--windowed",
        "--name",
        "Jineta",
        "--noupx",
        "--paths",
        str(ROOT),
        "--distpath",
        str(dist),
        "--specpath",
        str(work),
        "--workpath",
        str(work / "cache"),
        "--add-data",
        f"{stage}:.",
        "--collect-data",
        "webview",
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "playwright",
        "--exclude-module",
        "matplotlib",
        str(ROOT / "tools/portable.py"),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    exe = dist / "Jineta" / ("Jineta.exe" if sys.platform == "win32" else "Jineta")
    subprocess.run([str(exe), "--self-test"], cwd=dist, check=True, timeout=180)
    archive = shutil.make_archive(str(dist / "Jineta-portable"), "zip", dist, "Jineta")
    print(f"Checked {exe}\nArchive: {archive}")
    return exe


if __name__ == "__main__":
    if sys.platform != "win32":
        raise SystemExit("Build the Windows edition on Windows.")
    build()
