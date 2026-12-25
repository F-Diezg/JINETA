"""Desktop settings, a live training and the reopened report."""

import pytest

from estribo.training import options
from taller.folders import SUMMARY, lock_path
from taller.progress import PROGRESS, write_json
from tests.test_desktop import desktop
from tests.test_film import _browser
from tests.test_folders import complete
from tests.test_taller_train import Agent, world_of
from tribuna.server import start


def test_only_publish_after_exit(tmp_path):
    import time
    from types import SimpleNamespace

    from estribo.jobs import Job

    job = Job()
    job.started = time.monotonic()
    job.data = dict(active=True, stage="evaluation")
    job.final = dict(stage="completed", folder=str(tmp_path))
    job.channel = SimpleNamespace(poll=lambda: False, close=lambda: None)
    job.signal = SimpleNamespace(is_set=lambda: False)
    job.process = SimpleNamespace(
        is_alive=lambda: True, exitcode=0, join=lambda: None, close=lambda: None
    )
    assert job.status()["stage"] == "publishing"
    job.process.is_alive = lambda: False
    assert job.status()["stage"] == "completed"
    assert not job.status()["active"]


def test_the_report_of_a_run_opened_while_it_trained(tmp_path, monkeypatch):
    """Opened half way, finished later: its report is the finished one, not
    the one of the moment it was opened."""
    app = desktop(tmp_path, monkeypatch)
    folder = tmp_path / "run"
    complete(folder)
    write_json(folder / PROGRESS, {"stage": "imitation"})
    lock_path(folder).touch()
    app.workspace.remember("run", folder)
    assert app.command("recent", 0)["report"]["stage"] == "imitation"
    write_json(folder / SUMMARY, {"stage": "completed", "measured": 256})
    lock_path(folder).unlink()
    report = app.command("status")["report"]
    assert report["stage"] == "completed" and report["measured"] == 256
    recording = folder / "one.json"
    recording.touch()
    monkeypatch.setattr(app, "choose", lambda *_: recording)
    monkeypatch.setattr(app.source, "select", lambda _: None)
    assert app.command("recording")["report"] is None  # not a run


def test_new_and_replace(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    calls = []
    monkeypatch.setattr(app.job, "start", lambda *a, **k: calls.append((a, k)))
    path = app.workspace.root / "runs" / "test run"
    complete(path)
    config = dict(preset="Standard", name=path.name, workers=0, seed=0, replace=False)
    assert app.command("start", config)["screen"] == "Training"
    assert calls[0][0][0].name == "test run_002"
    assert calls[0][1]["steps"] == options()["presets"]["Standard"]
    assert calls[0][1]["workers"] == options()["automatic"]
    assert calls[0][1]["thrust"] is True  # each drone at its own pace (phase 20)
    app.command("start", dict(config, thrust=False))
    assert calls.pop()[1]["thrust"] is False
    config.update(replace=True)
    app.window.create_confirmation_dialog = lambda *_: False
    app.command("start", config)
    assert len(calls) == 1
    app.window.create_confirmation_dialog = lambda *_: True
    app.command("start", config)
    assert calls[-1][1]["overwrite"] and calls[-1][0][0] == path


@pytest.mark.skipif(not _browser(), reason="Needs Playwright and a browser")
def test_train_watch_and_export(tmp_path, monkeypatch):
    from playwright.sync_api import sync_playwright

    app = desktop(tmp_path, monkeypatch)
    server, url = start(app.source)
    errors = []
    try:
        with sync_playwright() as driver:
            browser = driver.chromium.launch(
                executable_path=_browser(),
                args=["--use-angle=swiftshader", "--no-proxy-server"],
            )
            page = browser.new_page(viewport={"width": 1000, "height": 680})
            # Software WebGL with 64 models shares CPUs with PPO under xdist.
            page.set_default_timeout(120_000)
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.expose_function("desktopCommand", app.command)
            page.add_init_script("window.pywebview={api:{call:window.desktopCommand}}")
            page.goto(url + "?desktop#/training")
            page.get_by_label("Budget").select_option("Custom")
            page.get_by_label("Requested steps").fill("1")
            page.get_by_label("Workers").select_option("2")
            page.get_by_label("Pace").select_option("own")
            page.get_by_text("Start training", exact=True).click()
            page.get_by_text("Watch live", exact=True).click(timeout=60000)
            page.wait_for_function(
                "window.tribuna?.feed?.player.entries.length>0", timeout=120000
            )
            assert page.locator("#help").count() == 0
            page.get_by_role("button", name="Training", exact=True).click()
            page.get_by_text("Training · Completed", exact=True).first.wait_for(
                timeout=300000
            )
            page.get_by_text("Strongest third by thrust", exact=True).wait_for()
            assert page.get_by_text("each drone at its own pace").count() == 1
            assert not errors
            browser.close()
        folder = app.published
        assert folder
        other = desktop(tmp_path, monkeypatch)
        assert other.command("recent", 0)["report"]["measured"] == 256
        assert other.command("report", "opened")["report"]["recorded"] == 64
        export = tmp_path / "a copy.npz"
        monkeypatch.setattr(other, "choose", lambda *_: export)
        assert "text" in other.command("export", "opened")
        assert export.read_bytes() == (folder / "policy.npz").read_bytes()
        assert world_of(Agent.load(export)).drone.name == "X500"
    finally:
        app.job.shutdown()
        server.shutdown()
        server.server_close()
