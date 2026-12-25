"""The viewer's preview of a course and a drone (tribuna.preview, phase 15):
one recording made in memory, the drone standing on the start; served to the
page as any recording; `python -m tribuna <course.yaml> --drone <drone.yaml>`
opens it, and says why when a file cannot be read."""

import json
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.campo.course import load_course
from jineta.core import quaternion
from jineta.jinete.contact import resting_height
from jineta.picadero.drone import IRIS_DRONE, load_drone
from jineta.picadero.recording import Lap, Recording, drone_shape
from tribuna.preview import preview
from tribuna.server import course_id, shape_id, start

ROOT = Path(__file__).resolve().parent.parent
COURSE_FILE = ROOT / "courses" / "first_course.yaml"
COURSE = load_course(COURSE_FILE)
X500 = load_drone(ROOT / "drones" / "x500.yaml")


def test_the_drone_stands_on_the_start():
    recording = preview(COURSE, X500)
    assert recording.info == {
        "preview": True,
        "drone": "X500",
        "plan": "the teacher's path 18.7 m to the finish, 6.55 s for the weakest "
        "drawn X500, 4.84 s for the strongest",
    }
    assert recording.courses == (COURSE,) and recording.steps == 0
    (lap,) = recording.laps
    assert lap.status == "standing" and lap.label == "X500 on its start"
    assert lap.duration == 0.0 and len(lap.times) == 1
    params, _, gear, _ = X500.profile
    height = resting_height(gear, params.mass)
    np.testing.assert_allclose(lap.positions[0], [1.5, 5.0, -height])
    np.testing.assert_allclose(lap.attitudes[0], quaternion.from_euler(0, 0, 0))
    np.testing.assert_array_equal(
        recording.shape.rotors, drone_shape(X500.profile).rotors
    )
    assert np.all(np.isnan(lap.pass_times)) and len(lap.pass_times) == 4


def test_a_lap_may_stand_but_not_do_anything_else():
    lap = preview(COURSE, IRIS_DRONE).laps[0]
    fields = {k: getattr(lap, k) for k in Lap.__dataclass_fields__}
    with pytest.raises(ValueError, match="unknown lap status 'flying'"):
        Lap(**{**fields, "status": "flying"})


def test_the_page_gets_it_as_any_recording():
    recording = preview(COURSE, X500)
    server, url = start(recording)
    try:

        def get(address):
            with urllib.request.urlopen(url + address) as response:
                return json.loads(response.read())

        poll = get("api/poll")
        assert poll["keys"] == [":0"] and poll["errors"] == []
        summary = poll["recordings"][0]
        assert summary["info"]["preview"] is True
        assert summary["laps"][0]["status"] == "standing"
        assert summary["laps"][0]["duration"] == 0.0
        assert get("api/course?index=0&course=0")["id"] == course_id(COURSE)
        assert get("api/drone?index=0")["id"] == shape_id(recording.shape)
        assert get("api/recording?index=0")["laps"][0]["label"] == "X500 on its start"
        assert get("api/log")["steps"] == []
    finally:
        server.shutdown()
        server.server_close()


def opened(monkeypatch, argv) -> list:
    """What `python -m tribuna <argv>` serves (the server is not started)."""
    import tribuna.__main__ as viewer

    served = []

    def spy_start(source, port):
        served.append(source)
        raise KeyboardInterrupt  # stop there

    monkeypatch.setattr(viewer, "start", spy_start)
    with pytest.raises(KeyboardInterrupt):
        viewer.main(argv)
    return served


def test_python_m_tribuna_shows_a_course_file(monkeypatch, capsys):
    (source,) = opened(monkeypatch, [str(COURSE_FILE)])
    assert isinstance(source, Recording) and source.info["drone"] == "Iris"
    (source,) = opened(
        monkeypatch, [str(COURSE_FILE), "--drone", str(ROOT / "drones" / "x500.yaml")]
    )
    assert source.info["drone"] == "X500"
    assert "Preview: X500 on its start of First course" in capsys.readouterr().out


def test_a_file_that_cannot_be_read_is_not_shown(monkeypatch, tmp_path):
    import tribuna.__main__ as viewer

    def never(source, port):
        raise AssertionError("the viewer should not start")

    monkeypatch.setattr(viewer, "start", never)

    data = yaml.safe_load(COURSE_FILE.read_text(encoding="utf-8"))
    data["gates"][0]["width"] = 0
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(
        SystemExit, match=r"Not shown: .*gates\[0\]\.width: must be > 0"
    ):
        viewer.main([str(bad)])
    with pytest.raises(SystemExit, match="Not shown"):
        viewer.main([str(COURSE_FILE), "--drone", str(tmp_path / "none.yaml")])
    with pytest.raises(SystemExit, match="--drone goes with a course file"):
        viewer.main([str(tmp_path), "--drone", str(ROOT / "drones" / "x500.yaml")])
