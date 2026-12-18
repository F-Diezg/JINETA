"""The builder's command line (taller, phase 15): `check` reads course and
drone files as a training does and says what they make (numbers by hand) or
what is wrong and where, and how a drone fits a course; `new` writes a
template that checks, and never writes over a file."""

from pathlib import Path

import pytest
import yaml

from jineta.jinete.profiles import IRIS as IRIS_PARAMS
from riendas.sih import px4_parameters
from taller.__main__ import main
from taller.check import drawn_thrust_to_weight, kind_of, thrust_to_weight

ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / "courses" / "first_course.yaml"
IRIS = ROOT / "drones" / "iris.yaml"
X500 = ROOT / "drones" / "x500.yaml"


def run(capsys, *args: str) -> tuple[int, str]:
    code = main([str(a) for a in args])
    return code, capsys.readouterr().out


def write(tmp_path: Path, name: str, data: dict) -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_the_iris_and_the_first_course(capsys):
    code, out = run(capsys, "check", IRIS, COURSE)
    assert code == 0 and out.rstrip().endswith("All is well.")
    # 4 x 5.84e-6 x 1100^2 N for 1.52 kg; hover: the inverse.
    assert "thrust-to-weight 1.90, hover thrust 0.527 of full" in out
    assert "13 spheres" in out and "centre of mass 0.054 m up" in out
    assert "PX4 rate loop: PX4's defaults\n" in out
    # Narrowed: thrust x 0.95-1.05, speed x 0.9-1.0 (squared), mass x 0.95-1.05.
    assert "thrust-to-weight drawn from 1.39 to 2.10, latency 5-30 ms" in out
    assert "room 18 x 10 x 4 m, 4 gates, 3 obstacles, time limit 30 s" in out
    # Through a 1.6 m rectangle: 0.8 - 0.22 - 0.128 m.
    assert "the Iris on it" in out and "gates[0] 0.45 m" in out


def test_the_x500_says_its_own_px4_and_ranges(capsys):
    code, out = run(capsys, "check", X500)
    assert code == 0
    assert "thrust-to-weight 1.69, hover thrust 0.592 of full" in out
    assert "PX4's defaults but MC_ROLLRATE_P 0.14" in out
    assert "IMU_GYRO_CUTOFF 30" in out
    assert "Jineta's loops: the Iris's gains" in out


def test_thrust_to_weight_by_hand():
    from jineta.picadero.drone import IRIS_DRONE

    nominal = 4 * 5.84e-6 * 1100.0**2 / (1.52 * 9.80665)
    assert thrust_to_weight(IRIS_DRONE) == pytest.approx(nominal)
    low, high = drawn_thrust_to_weight(IRIS_DRONE)
    assert low == pytest.approx(nominal * 0.95 * 0.9**2 / 1.05)
    assert high == pytest.approx(nominal * 1.05 / 0.95)


def test_a_course_alone_is_checked_with_the_iris(capsys):
    code, out = run(capsys, "check", COURSE)
    assert code == 0 and "the Iris on it" in out


def test_a_mistake_says_where_and_fails(tmp_path, capsys):
    data = yaml.safe_load(COURSE.read_text(encoding="utf-8"))
    data["gates"][2]["width"] = -1
    path = write(tmp_path, "bad.yaml", data)
    code, out = run(capsys, "check", path, IRIS)
    assert code == 1
    assert f"error: {path}: gates[2].width: must be > 0" in out
    assert out.rstrip().endswith("Something is wrong: see the errors above.")


def test_a_drone_that_does_not_fit_fails(tmp_path, capsys):
    data = yaml.safe_load(COURSE.read_text(encoding="utf-8"))
    data["gates"][1]["radius"] = 0.3
    code, out = run(capsys, "check", write(tmp_path, "small.yaml", data), X500)
    assert code == 1
    assert "error: gates[1]: the X500 reaches" in out and "(level and centred)" in out


def test_a_gap_under_the_training_margin_is_a_warning(tmp_path, capsys):
    data = yaml.safe_load(COURSE.read_text(encoding="utf-8"))
    data["gates"][1]["radius"] = 0.35 + 0.03  # the Iris reaches 0.349 m out
    code, out = run(capsys, "check", write(tmp_path, "tight.yaml", data))
    assert code == 0
    assert "warning: gates[1]: 0.031 m, less than the training's margin" in out


def test_a_drone_with_its_px4_file_gets_its_notes(tmp_path, capsys):
    data = yaml.safe_load(IRIS.read_text(encoding="utf-8"))
    data["px4"] = {"source": "my Iris", "file": "iris.params"}
    values = px4_parameters(IRIS_PARAMS)  # the Iris's allocation, as SIH has it
    values.update(
        {f"CA_ROTOR{i}_KM": 0.05 * r.spin for i, r in enumerate(IRIS_PARAMS.rotors)}
    )
    values["MC_ROLLRATE_K"] = 1.1
    del values["THR_MDL_FAC"]
    lines = "".join(f"1\t1\t{k}\t{float(v)!r}\t9\n" for k, v in values.items())
    (tmp_path / "iris.params").write_text(lines, encoding="utf-8")
    code, out = run(capsys, "check", write(tmp_path, "iris.yaml", data))
    assert code == 0
    assert "MC_ROLLRATE_K 1.1" in out
    assert "note: PX4's moment constants (CA_ROTORn_KM, 0.05 to 0.05)" in out


def test_files_that_are_neither_or_two_drones(tmp_path, capsys):
    code, out = run(capsys, "check", write(tmp_path, "list.yaml", {"a": 1}))
    assert code == 1 and "neither a course file" in out
    code, out = run(capsys, "check", tmp_path / "missing.yaml")
    assert code == 1 and "missing.yaml" in out
    code, out = run(capsys, "check", IRIS, X500, COURSE)
    assert code == 1 and "one drone at a time" in out
    assert kind_of({"gates": []}) == "course" and kind_of({"vehicle": {}}) == "drone"


@pytest.mark.parametrize("kind, source", [("course", COURSE), ("drone", IRIS)])
def test_a_template_checks_and_is_not_written_twice(tmp_path, capsys, kind, source):
    path = tmp_path / "new" / f"my_{kind}.yaml"
    code, out = run(capsys, "new", kind, path)
    assert code == 0 and f"python -m taller check {path}" in out
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data["name"] == f"My {kind}"
    original = yaml.safe_load(source.read_text(encoding="utf-8"))
    assert {**data, "name": original["name"]} == original
    assert path.read_text(encoding="utf-8").startswith("# Made by `python -m taller")
    code, out = run(capsys, "check", path)
    assert code == 0
    before = path.read_text(encoding="utf-8")
    code, out = run(capsys, "new", kind, path)
    assert code == 1 and "already exists" in out
    assert path.read_text(encoding="utf-8") == before
