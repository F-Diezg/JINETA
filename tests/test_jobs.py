"""Exercise a real spawned trainer and its simulation workers."""

import time

import pytest

from estribo.jobs import Job
from taller.folders import SUMMARY, lock_path, snapshot
from taller.progress import PROGRESS
from tests.test_desktop import desktop
from tests.test_taller_train import COURSE, X500


def wait(job, until):
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        state = job.status()
        if until(state):
            return state
        time.sleep(0.1)
    job.shutdown()
    pytest.fail(str(state))


def launch(job, out, **kwargs):
    job.start(
        out, course_file=COURSE, drone_file=X500, steps=1, swarm=2, measured=4, **kwargs
    )


def test_two_workers(tmp_path):
    job = Job()
    out = tmp_path / "works"
    launch(job, out, workers=2)
    with pytest.raises(ValueError, match="already"):
        launch(job, out)
    result = wait(job, lambda s: not s["active"])
    assert result["stage"] == "completed", result
    assert snapshot(out / SUMMARY)["steps"] == 30720
    assert not lock_path(out).exists()
    launch(job, tmp_path / "bad", workers=5)
    result = wait(job, lambda s: not s["active"])
    assert result["stage"] == "failed" and "invalid" in result["error"]


def test_close_while_running(tmp_path, monkeypatch):
    app = desktop(tmp_path, monkeypatch)
    out = tmp_path / "cancel"
    launch(app.job, out, workers=2)
    app.window.create_confirmation_dialog = lambda *_: False
    assert not app.closing()
    state = wait(app.job, lambda s: "folder" in s or not s["active"])
    assert state["active"]
    app.window.create_confirmation_dialog = lambda *_: True
    assert app.closing()
    app.job.shutdown()
    assert app.job.process is None
    assert snapshot(out / PROGRESS)["stage"] == "cancelled"
    assert not (out / SUMMARY).exists() and not lock_path(out).exists()


def ending_job(exitcode=0):
    """The trainer can close its pipe just before its process exits."""
    from unittest.mock import Mock

    job = Job()
    job.started = time.monotonic()
    job.process = Mock(exitcode=exitcode)
    job.process.is_alive.side_effect = [True, False]
    job.channel = Mock()
    job.signal = Mock()
    job.signal.is_set.return_value = False
    job.data = dict(active=True, stage="evaluation")
    job.final = {}
    return job


@pytest.mark.parametrize("stage", ["completed", "cancelled", "failed"])
@pytest.mark.parametrize("when", ["poll", "recv"])
def test_windows_pipe_closes_after_last_message(stage, when):
    job = ending_job()
    broken = BrokenPipeError(109, "The pipe has been ended")
    reply = dict(stage=stage, detail="last message")
    if when == "poll":
        job.channel.poll.side_effect = [True, broken, broken]
        job.channel.recv.return_value = reply
    else:
        job.channel.poll.return_value = True
        job.channel.recv.side_effect = [reply, broken, EOFError()]
    assert job.status()["active"]
    process = job.process
    result = job.status()
    assert not result["active"] and result["stage"] == stage
    assert result["detail"] == "last message"
    job.channel.close.assert_called_once()
    process.join.assert_called_once()
    process.close.assert_called_once()


@pytest.mark.parametrize("code", [0, 9])
def test_closed_pipe_without_confirmation_is_not_success(tmp_path, code):
    from taller.progress import write_json

    job = ending_job(code)
    job.data["folder"] = str(tmp_path)
    write_json(tmp_path / PROGRESS, {"stage": "completed"})
    job.channel.poll.side_effect = BrokenPipeError(109, "The pipe has been ended")
    job.shutdown()
    result = job.status()
    assert result["stage"] == "failed"
    assert "unexpectedly" in result["error"]


def test_completed_then_a_bad_exit_is_a_failure():
    """The trainer said completed, then died before exiting cleanly."""
    job = ending_job(9)
    job.channel.poll.side_effect = [True, False, False]
    job.channel.recv.return_value = dict(stage="completed")
    assert job.status()["stage"] == "publishing"
    result = job.status()
    assert not result["active"] and result["stage"] == "failed"
    assert "(9)" in result["error"]


def test_unrelated_channel_errors_are_visible():
    job = ending_job()
    job.channel.poll.side_effect = PermissionError("test error")
    with pytest.raises(PermissionError):
        job.status()
