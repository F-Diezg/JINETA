"""The packaged inventory is offline, scoped and includes attribution."""

import subprocess
import sys
from pathlib import Path

from tools.build_windows import resources
from tribuna.models import catalogue


def test_resources(tmp_path):
    stage = tmp_path / "a path with spaces"
    resources(stage)
    models = stage / "tribuna/models"
    assert [m.name for m in catalogue(models)] == ["x500"]
    assert not (models / "iris.glb").exists()
    for path in (
        "tribuna/web/index.html",
        "tribuna/web/assets/page.js",
        "tribuna/web/LICENSES.txt",
        "tribuna/models/LICENSE-x500.txt",
        "tribuna/models/x500.glb",
        "policies/teacher_x500_first.npz",
        "policies/thrust_iris_first.npz",
        "policies/thrust_x500_first.npz",
        "drones/iris.yaml",
        "drones/x500.yaml",
        "courses/first_course.yaml",
        "jineta/guarnes/catalog.yaml",
        "jineta/guarnes/lipo.json",
        "jineta/guarnes/LICENSE-setuav.txt",
    ):
        assert (stage / path).stat().st_size > 0
    notices = (stage / "THIRD-PARTY.txt").read_text(encoding="utf-8")
    assert "CPython" in notices and "## numpy" in notices


def test_worker_entry():
    subprocess.run(
        [sys.executable, "-m", "estribo", "--self-test"],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        timeout=150,
    )
