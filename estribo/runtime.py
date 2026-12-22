"""Early startup checks shared by the source and portable editions."""

import multiprocessing
import sys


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
    from jineta.doma.policy import Agent
    from tribuna.models import catalogue

    report, _ = Builder().inspect()
    if not report["ok"]:
        raise ValueError(report["lines"])
    Agent.load(ROOT / "policies/teacher_x500_first.npz")
    if "x500" not in {model.name for model in catalogue()}:
        raise FileNotFoundError("X500 catalogue entry")
    for item in (
        "LICENSE",
        "tribuna/web/index.html",
        "tribuna/web/assets/page.js",
        "tribuna/web/assets/index.css",
        "tribuna/web/LICENSES.txt",
        "tribuna/models/x500.glb",
        "tribuna/models/LICENSE-x500.txt",
    ):
        if not (ROOT / item).is_file():
            raise FileNotFoundError(item)
    if getattr(sys, "frozen", False):
        if not (ROOT / "THIRD-PARTY.txt").exists():
            raise FileNotFoundError("THIRD-PARTY.txt")
        if (ROOT / "tribuna/models/iris.glb").exists():
            raise ValueError("Check Iris redistribution terms first.")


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
    import os

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    try:
        check_browser()
        if "--self-test" in sys.argv:
            self_test()
        else:
            from estribo.__main__ import main

            main()
    except Exception as error:
        if sys.platform == "win32" and "--self-test" not in sys.argv:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, str(error), "Jineta", 16)
            raise SystemExit(1) from error
        raise
