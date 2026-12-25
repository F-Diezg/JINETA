"""The automatic teacher's survey (phase 16, step 6): one drone on the first
course and a random one, its rows and its summary."""

import csv
import sys

import numpy as np
import pytest

from examples import teacher_survey
from examples.iris_course import COURSE_FILE
from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import plan_path
from jineta.picadero.training import RECORDED_LAPS
from jineta.picadero.world import world_of
from tribuna.run import Run


def test_the_survey_writes_a_row_per_course_and_sums_them_up(
    monkeypatch, tmp_path, capsys
):
    """Two courses flown by two workers at once (phase 17): their rows in
    order, the same as one course flown here; each course's laps for the
    viewer, its stages in order, and the copy in its world. (Every drone at the
    weakest's pace, `--no-thrust`, whose copy flies most of so few drones.)"""
    argv = ["--courses", "1", "--drones", "4", "--drone", "drones/x500.yaml"]
    argv += ["--out", str(tmp_path), "--workers", "2", "--laps", "3"]
    argv += ["--no-thrust"]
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
        assert float(row["teacher_crashed_after"]) == 0.0
        assert row["ppo_share"] == ""
    assert "X500: 2 of 2 courses planned" in capsys.readouterr().out
    # The first course again, in this process, without laps: the same row.
    job = teacher_survey.Job(
        "drones/x500.yaml", "first", load_course(COURSE_FILE),
        tmp_path / "again", 4, 7, True, 0, False,
    )  # fmt: skip
    again = teacher_survey.teach_one(job)
    for key in ("teacher_share", "teacher_s", "copy_share", "copy_s"):
        assert float(rows[0][key]) == pytest.approx(again[key], rel=1e-12)
    assert not (tmp_path / "again" / teacher_survey.TEACHER).exists()
    # The laps of every course, for the viewer.
    for name in ("first", "random0"):
        run = Run(tmp_path / f"X500_{name}")
        run.poll()
        assert [stage.name for stage in run.stages()] == ["1_teacher", "2_copy"]
        teacher, copy = run.recordings
        assert [lap.label for lap in teacher.laps] == [
            "drawn drone 1", "drawn drone 2", "drawn drone 3",
        ]  # fmt: skip
        assert teacher.info["teacher"] and len(copy.laps) == 3
        # Both with the path the teacher flew (phase 17, step 3).
        course = run.recordings[0].courses[0]
        planned = plan_path(course, load_drone("drones/x500.yaml").profile)
        for recording in (teacher, copy):
            np.testing.assert_allclose(
                recording.paths[0], planned.polyline(), atol=5e-5
            )
        assert all(lap.status == "finished" for lap in teacher.laps)
        agent = Agent.load(tmp_path / f"X500_{name}" / teacher_survey.COPY_AGENT)
        world = world_of(agent)
        assert world.drone.name == "X500" and world.stop is not None
        assert world.course.name == run.recordings[0].courses[0].name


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
    "argv",
    [
        ["--courses", "-1"],
        ["--drones", "0"],
        ["--train", "-1"],
        ["--laps", "-1"],
        ["--workers", "0"],
    ],
)
def test_the_survey_refuses_what_it_cannot_do(monkeypatch, argv):
    monkeypatch.setattr(sys, "argv", ["teacher_survey", *argv])
    with pytest.raises(SystemExit):
        teacher_survey.main()


def test_ppo_refines_a_course_s_copy_in_its_own_stage(tmp_path):
    """One update of PPO from the copy `teach_one` kept: its stage after the
    teacher's and the copy's, with its log and its evaluations' laps; the
    row gets PPO's numbers and keeps the others."""
    job = teacher_survey.Job(
        "drones/x500.yaml", "first", load_course(COURSE_FILE), tmp_path, 4, 7, True, 2
    )
    row = teacher_survey.teach_one(job)
    refined = teacher_survey.refine_one(job, row, 1, 1)
    assert refined["copy_share"] == row["copy_share"]
    assert 0.0 <= refined["ppo_share"] <= 1.0 and refined["ppo_crashed_after"] >= 0.0
    assert refined["seconds"] >= row["seconds"]
    run = Run(tmp_path)
    run.poll()
    assert [stage.name for stage in run.stages()] == ["1_teacher", "2_copy", "3_ppo"]
    assert (tmp_path / teacher_survey.PPO_STAGE / "log.csv").is_file()
    ppo = [r for i, r in enumerate(run.recordings) if run.stage(i).name == "3_ppo"]
    # The start and the end, each a training's evaluation (8 drawn drones).
    assert len(ppo) == 2 and all(len(r.laps) == RECORDED_LAPS for r in ppo)
