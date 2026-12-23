"""A failed replacement never costs an existing training."""

from pathlib import Path

import pytest

from taller.folders import (
    SUMMARY,
    destination,
    lock_path,
    numbered,
    recognised,
    safe_name,
    save_summary,
    snapshot,
)
from taller.progress import PROGRESS, write_json


def complete(path):
    (path / "1_teacher/laps").mkdir(parents=True)
    (path / "2_training").mkdir()
    (path / "2_training/log.csv").touch()
    (path / "policy.npz").write_bytes(b"new")
    write_json(path / PROGRESS, {"stage": "completed"})


def test_replace(tmp_path):
    out = tmp_path / "run"
    with destination(out, False) as live:
        assert live == out
        complete(out)
        with pytest.raises(ValueError, match="reserved"), destination(out, True):
            pass
    (out / "policy.npz").write_bytes(b"old")
    with pytest.raises(ValueError, match="earlier"), destination(out, False):
        pass
    assert numbered(out).name == "run_002"
    with pytest.raises(KeyboardInterrupt), destination(out, True) as work:
        assert work != out
        raise KeyboardInterrupt
    assert (out / "policy.npz").read_bytes() == b"old"
    with destination(out, True) as work:
        complete(work)
        save_summary(work, {"stage": "completed"})
    assert snapshot(out / SUMMARY)["stage"] == "completed"
    assert (out / "policy.npz").read_bytes() == b"new"
    assert next(tmp_path.glob("run.previous-*/policy.npz")).read_bytes() == b"old"


def test_unrelated_or_active(tmp_path):
    (tmp_path / "notes").touch()
    with pytest.raises(ValueError), destination(tmp_path, True):
        pass
    complete(tmp_path)
    write_json(tmp_path / PROGRESS, {"stage": "ppo"})
    assert not recognised(tmp_path)
    with pytest.raises(ValueError), destination(tmp_path, True):
        pass
    assert (tmp_path / "notes").exists()
    for name in ("..", "../escape", "a/b", "C:\\a", "NUL", ".. /"):
        assert Path(safe_name(name)).name == safe_name(name) and safe_name(name) != ".."


def test_unrelated_folder_is_refused_before_training(tmp_path):
    """--overwrite on someone else's folder stops at once, not after a long
    training, and leaves nothing behind."""
    out = tmp_path / "photos"
    out.mkdir()
    (out / "a.jpg").touch()
    trained = False
    with pytest.raises(ValueError, match="unrelated"), destination(out, True):
        trained = True
    assert not trained
    assert [p.name for p in tmp_path.iterdir()] == ["photos"]
    assert [p.name for p in out.iterdir()] == ["a.jpg"]


def test_failed_swap_restores_the_earlier_run(tmp_path, monkeypatch):
    """Windows refuses to rename a folder with a file open: the earlier run
    goes back to its place and the new one stays beside it."""
    out = tmp_path / "run"
    complete(out)
    (out / "policy.npz").write_bytes(b"old")
    rename = Path.rename

    def busy(self, target):
        if ".partial-" in self.name:
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", busy)
    with pytest.raises(PermissionError), destination(out, True) as work:
        complete(work)
    assert (out / "policy.npz").read_bytes() == b"old"
    assert not list(tmp_path.glob("run.previous-*"))
    assert next(tmp_path.glob("run.partial-*/policy.npz")).read_bytes() == b"new"
    assert not lock_path(out).exists()


def test_incomplete_replacement_is_not_published(tmp_path):
    out = tmp_path / "run"
    complete(out)
    (out / "policy.npz").write_bytes(b"old")
    with pytest.raises(ValueError, match="incomplete"), destination(out, True) as work:
        (work / "policy.npz").write_bytes(b"half")
    assert (out / "policy.npz").read_bytes() == b"old"
    assert not list(tmp_path.glob("run.previous-*"))
