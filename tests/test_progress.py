"""PPO reports all updates, including those between evaluations."""

import json
import time

from taller.progress import BATCH, PROGRESS, Progress


def test_progress(tmp_path):
    p = Progress(2 * BATCH + 1, time.perf_counter())
    p.folder = tmp_path
    p.stage("imitation")
    assert not list(tmp_path.glob("*.json"))
    for i in range(1, 4):
        row = dict(iteration=i, steps=i * BATCH, seconds=i * 2)
        if i == 1:
            row.update(eval_status="0/64", eval_lap_time=float("nan"))
        assert f"{i}/3" in p.update(row)
        state = json.loads((tmp_path / PROGRESS).read_text())
        assert state["steps"] == i * BATCH and state["total"] == 3 * BATCH
        assert state["remaining"] == 2 * (3 - i)
        assert state["lap"] is None and state["validation"] == "0/64"
