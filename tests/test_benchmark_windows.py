"""Comparable runs and frame measurements on the 64-drone workload."""

import pytest

from tests.test_film import _browser
from tools.benchmark_windows import SAMPLE, metrics, schedule


def test_repeated_settings():
    assert list(schedule(2)) == [(1, 4), (1, 8), (1, 16), (2, 16), (2, 8), (2, 4)]
    values = metrics(dict(times=[10] * 19 + [30], hidden=False))
    assert values == dict(frames=20, fps=90.91, p95_ms=10)
    for hidden, times in ((True, [10, 20]), (False, [])):
        with pytest.raises(RuntimeError):
            metrics(dict(hidden=hidden, times=times))


@pytest.mark.skipif(not _browser(), reason="Needs Playwright and a browser")
def test_live_frame_sample(tmp_path):
    from tests.swarm_run import swarm_run
    from tests.test_tribuna_app import Page

    page = Page(swarm_run(tmp_path / "live"), size=(960, 680))
    try:
        page.js(SAMPLE)
        page.page.wait_for_function(
            "window.bench.times.length>=2", timeout=180000, polling=250
        )
        assert metrics(page.js("window.bench"))["fps"] > 0
        assert not page.errors
    finally:
        page.close()
