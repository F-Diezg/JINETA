"""Map desktop controls to the same settings, files and reports as taller."""

import os
from pathlib import Path
from uuid import uuid4

from taller.check import read
from taller.folders import SUMMARY, lock_path, numbered, recognised, safe_name, snapshot
from taller.progress import BATCH, PROGRESS
from taller.results import PRESETS
from taller.train import DEMONSTRATORS, POLICY_FILE, default_out, default_workers


def options():
    return dict(
        presets=PRESETS,
        batch=BATCH,
        automatic=default_workers(),
        workers=[n for n in range(1, DEMONSTRATORS + 1) if DEMONSTRATORS % n == 0],
    )


def start(app, arg):
    if app.job.status()["active"]:
        raise ValueError("A training is already running.")
    course, drone = app.builder.pair()
    preset = arg["preset"]
    steps = arg["steps"] if preset == "Custom" else PRESETS[preset]
    workers = arg["workers"] or default_workers()
    seed = arg["seed"]
    if (
        any(type(n) is not int for n in (steps, workers, seed))
        or steps < 1
        or seed < 0
        or workers not in options()["workers"]
    ):
        raise ValueError("Check the step count, worker count and seed.")
    name = arg["name"].strip() or default_out(course, read(drone)[1]).name
    out = app.workspace.root / "runs" / safe_name(name)
    replace = arg["replace"] is True
    thrust = arg.get("thrust", True) is not False  # each drone at its own pace
    if replace:
        if not recognised(out) or lock_path(out).exists():
            raise ValueError("Only a completed, inactive Jineta run can be replaced.")
        if not app.window.create_confirmation_dialog(
            "Replace existing run", f"Replace {out}? The previous run will be kept."
        ):
            return {}
    else:
        out = numbered(out)
    app.job.start(
        out,
        course_file=course,
        drone_file=drone,
        steps=steps,
        workers=workers,
        seed=seed,
        overwrite=replace,
        thrust=thrust,
    )
    app.published = None
    return dict(screen="Training", job=app.job.status())


def status(app):
    job = app.job.status()
    if not job["active"] and job["stage"] == "completed" and not app.published:
        folder = Path(job["folder"])
        app.published = folder
        app.workspace.remember("run", folder)
        if app.run and (app.run == folder or not app.run.exists()):
            app.run = folder
            if app.view == "Run":
                app.show("Run", folder)
    return dict(job=job)


def report(folder):
    data = snapshot(folder / SUMMARY) or snapshot(folder / PROGRESS)
    if not lock_path(folder).exists() and data.get("stage") not in (
        None,
        "completed",
        "cancelled",
        "failed",
    ):
        data["stage"] = "interrupted"
    return dict(data, folder=str(folder))


def export_policy(folder, path):
    """Keep the saved agent and its world byte for byte."""
    if path.suffix == "":
        path = path.with_suffix(".npz")
        if path.exists():
            raise ValueError("File exists. Select the exact file.")
    if path.suffix.lower() != ".npz" or not recognised(folder):
        raise ValueError("Choose .npz and a completed run.")
    source = folder / POLICY_FILE
    if source.resolve() == path.resolve():
        return
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(source.read_bytes())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def result_action(app, action, which):
    if which == "opened":
        folder = app.run
    else:
        current = app.job.status().get("folder")
        folder = Path(current) if current else None
    if not folder or not folder.is_dir():
        raise ValueError("Open a run folder first.")
    if action == "watch":
        return app._open("run", folder)
    if action == "folder":
        os.startfile(str(folder))
    elif action == "export":
        path = app.choose(
            "SAVE",
            app.workspace.root / "policies",
            "Policy (*.npz)",
            folder.name + ".npz",
        )
        if path:
            export_policy(folder, path)
            return dict(text=f"Policy and world saved in {path}")
    else:
        return dict(screen="Training", report=report(folder))
    return {}
