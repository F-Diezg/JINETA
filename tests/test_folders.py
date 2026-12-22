"""A failed replacement never costs an existing training."""

from pathlib import Path

import pytest

from taller.folders import (
    SUMMARY,
    destination,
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
