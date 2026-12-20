"""The automatic teacher's survey (phase 16, step 6): one drone on the first
course and a random one, its rows and its summary."""

import csv
import sys

import pytest

from examples import teacher_survey


def test_the_survey_writes_a_row_per_course_and_sums_them_up(
    monkeypatch, tmp_path, capsys
):
    argv = ["--courses", "1", "--drones", "4", "--drone", "drones/x500.yaml"]
    argv += ["--out", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", ["teacher_survey", *argv])
    teacher_survey.main()
    with open(tmp_path / "survey.csv", encoding="ascii") as file:
        rows = list(csv.DictReader(file))
    assert [row["course"] for row in rows] == ["first", "random0"]
    assert list(rows[0]) == list(teacher_survey.COLUMNS)
    for row in rows:
        assert row["drone"] == "X500" and row["refused"] == ""
        assert float(row["teacher_share"]) == 1.0
        assert float(row["copy_share"]) >= 0.75
        assert row["ppo_share"] == ""
    assert "X500: 2 of 2 courses planned" in capsys.readouterr().out


def test_the_summary_counts_courses_and_ppos_change():
    def row(name, teacher, copy, ppo="", ppo_s="", copy_s=6.0, refused=""):
        return {
            "drone": "Iris", "course": name, "refused": refused,
            "teacher_share": teacher, "copy_share": copy, "copy_s": copy_s,
            "ppo_share": ppo, "ppo_s": ppo_s,
        }  # fmt: skip

    rows = [
        row("a", 1.0, 0.97, ppo=1.0, ppo_s=5.5),
        row("b", 0.9, 0.96, ppo=0.8, ppo_s=5.9),
        row("c", 0.99, 0.5),
        row("d", "", "", refused="gates[0]: ..."),
    ]
    lines = teacher_survey.summary(rows)
    assert lines[0] == (
        "Iris: 3 of 4 courses planned; the teacher finishes 95 % or more on 2, "
        "its copy on 2"
    )
    assert (
        lines[1]
        == "  PPO on 2: 95 % or more on 1, the lap -0.30 s against the copy on average"
    )


@pytest.mark.parametrize(
    "argv", [["--courses", "-1"], ["--drones", "0"], ["--train", "-1"]]
)
def test_the_survey_refuses_what_it_cannot_do(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["teacher_survey", *argv])
    with pytest.raises(SystemExit):
        teacher_survey.main()
