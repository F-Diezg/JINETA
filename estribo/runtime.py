"""Early startup checks shared by the source and portable editions."""

import multiprocessing
import os
import sys
from contextlib import contextmanager
from pathlib import Path


def preferences() -> Path:
    """This user's settings folder, outside the installation."""
    return Path(os.getenv("LOCALAPPDATA", Path.home() / ".config")) / "Jineta"


@contextmanager
def single_instance(path: Path):
    """Hold a lock on `path` while the window is open. A second Jineta would
    overwrite the first one's recent files, so it refuses to start. The
    system frees the lock when the process ends, even after a crash: the
    file staying there means nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = os.open(path, os.O_RDWR | os.O_CREAT)
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise RuntimeError(
                "Jineta is already open. Use that window. If you have just "
                "closed it, wait for its training to stop and try again."
            ) from None
        yield
    finally:
        os.close(handle)


def check_browser():
    """Avoid silently falling back to the legacy MSHTML renderer."""
    if sys.platform == "win32":
        from webview.platforms.winforms import renderer

        if renderer != "edgechromium":
            raise RuntimeError(
                "Install Microsoft Edge WebView2 Runtime and .NET Framework 4.8, "
                "then restart Jineta."
            )


def check_assets():
    """Run inside a spawned child, including in the frozen program."""
    from estribo.builder import ROOT, Builder
    from estribo.hangar import judge, parts
    from jineta.doma.policy import Agent
    from jineta.picadero.drone import load_drone
    from taller.library import DRONES, library
    from tribuna.models import catalogue

    report, _ = Builder().inspect()
    if not report["ok"]:
        raise ValueError(report["lines"])
    Agent.load(ROOT / "policies/teacher_x500_first.npz")
    first = parts(None, None)["builds"][0]
    if judge(None, first)["problems"]:
        raise ValueError("The hangar's first drone has something wrong.")
    if {model.name for model in catalogue()} != {"x500", "iris"}:
        raise FileNotFoundError("the drones' models")
    for entry in library():
        load_drone(DRONES / entry.file)
    for item in (
        "LICENSE",
        "tribuna/web/index.html",
        "tribuna/web/assets/page.js",
        "tribuna/web/assets/index.css",
        "tribuna/web/LICENSES.txt",
        "tribuna/models/x500.glb",
        "tribuna/models/LICENSE-x500.txt",
        "tribuna/models/iris.glb",
        "tribuna/models/LICENSE-iris.txt",
        "jineta/guarnes/LICENSE-setuav.txt",
    ):
        if not (ROOT / item).is_file():
            raise FileNotFoundError(item)
    if getattr(sys, "frozen", False):
        if not (ROOT / "THIRD-PARTY.txt").exists():
            raise FileNotFoundError("THIRD-PARTY.txt")


def self_test():
    child = multiprocessing.get_context("spawn").Process(target=check_assets)
    child.start()
    child.join(120)
    if child.is_alive():
        child.terminate()
        child.join()
        raise RuntimeError("The startup check timed out.")
    if child.exitcode:
        raise RuntimeError(f"Packaged worker failed ({child.exitcode}).")


def launch():
    multiprocessing.freeze_support()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        check_browser()
        if "--self-test" in sys.argv:
            self_test()
        else:
            from estribo.__main__ import main

            with single_instance(preferences() / "window.lock"):
                main()
    except Exception as error:
        if sys.platform == "win32" and "--self-test" not in sys.argv:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, str(error), "Jineta", 16)
            raise SystemExit(1) from error
        raise
