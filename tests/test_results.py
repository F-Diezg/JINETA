"""Presets and a fair comparison, including runs with no finishes."""

import numpy as np

from jineta.escuadron.referee import CRASHED, FINISHED, TIMEOUT
from taller import train
from taller.__main__ import main
from taller.results import PRESETS, measure, warning


def test_measure():
    status = np.array([CRASHED, FINISHED, TIMEOUT, FINISHED])
    times = np.array([1.0, 6.0, 20.0, 8.0])
    crossed = np.ones(4, dtype=bool)
    gap = np.array([0.0, 0.2, 0.01, 0.3])
    result = measure(status, times, crossed, gap)
    assert result == dict(
        n=4,
        finished=2,
        crashed=1,
        timeout=1,
        crashed_after_finish=1,
        timeout_after_finish=1,
        seconds=7.0,
        clearance=0.2,
    )
    lost = measure(np.full(4, CRASHED), times, crossed, gap)
    assert lost["seconds"] is lost["clearance"] is None
    assert warning(result, lost) and not warning(result, result)
    assert not warning(lost, result)


def test_presets(monkeypatch):
    calls = []
    monkeypatch.setattr(train, "run", lambda *args: calls.append(args))
    assert PRESETS == dict(Quick=737280, Standard=2949120, Extended=5898240)
    for option, n in [([], train.STEPS), (["--preset", "Quick"], 737280)]:
        main(["train", "course", "drone", *option])
        assert calls[-1][3] == n
    assert train.STEPS == 2949120
    for cores, workers in [(16, 4), (4, 4), (3, 3), (2, 2), (None, 1)]:
        monkeypatch.setattr(train.os, "cpu_count", lambda n=cores: n)
        assert train.default_workers() == workers
