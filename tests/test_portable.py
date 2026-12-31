"""The packaged inventory is offline, scoped and includes attribution."""

import subprocess
import sys
from pathlib import Path

from tools.build_windows import resources
from tribuna.models import catalogue

ROOT = Path(__file__).resolve().parents[1]


def test_resources(tmp_path):
    stage = tmp_path / "a path with spaces"
    resources(stage)
    models = stage / "tribuna/models"
    assert sorted(m.name for m in catalogue(models)) == ["iris", "x500"]
    terms = (models / "LICENSE-iris.txt").read_text(encoding="utf-8")
    assert "Apache License" in terms and "BSD 3-Clause" in terms
    for path in (ROOT / "drones").glob("*.yaml"):  # the whole library
        assert (stage / "drones" / path.name).read_bytes() == path.read_bytes()
    for path in (
        "tribuna/web/index.html",
        "tribuna/web/assets/page.js",
        "tribuna/web/LICENSES.txt",
        "tribuna/models/LICENSE-x500.txt",
        "tribuna/models/x500.glb",
        "tribuna/models/iris.glb",
        "taller/library.yaml",
        "taller/library_flights.json",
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
