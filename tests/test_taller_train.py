"""`python -m taller train` (phase 17, step 4): from a course file and a drone
file to a policy, its run laid out for the viewer, its numbers the policy's
own; the refusals said before anything is trained."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.picadero.drone import load_drone
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.plan import plan_path
from jineta.picadero.teacher import MEASURE_SEED, teacher_lab
from jineta.picadero.training import evaluate_drawn
from jineta.picadero.world import world_of
from taller import train
from taller.__main__ import main
from tribuna.run import Run

ROOT = Path(__file__).resolve().parent.parent
COURSE = ROOT / "courses" / "first_course.yaml"
X500 = ROOT / "drones" / "x500.yaml"


def test_the_workers_share_the_drones_evenly():
    assert train.default_workers(96, 8) == 8
    assert train.default_workers(96, 7) == 6  # 7 does not divide 96
    assert train.default_workers(96, 5) == 4
    assert train.default_workers(96, 1) == 1
    assert train.default_workers(96, 200) == 96
    assert train.default_workers(96, 0) == 1


def test_the_default_folder_names_the_drone_and_the_course():
    drone = load_drone(X500)
    assert train.default_out(COURSE, drone) == Path("runs") / "X500_first_course"


def test_a_run_from_two_files(tmp_path):
    """One update of PPO, 12 drawn drones measured and 5 recorded: the
    teacher's laps, the training's and the policy's swarm, in that order,
    each with the planned path; the policy keeps its world, and what is said
    of it is what it flies."""
    said = []
    out = tmp_path / "run"
    code = train.run(
        COURSE, X500, out, steps=1, workers=1, swarm=5, say=said.append, measured=12
    )
    text = "\n".join(said)
    assert code == 0, text
    assert "the teacher's path 18.7 m to the finish, 6.55 s" in text
    assert "The teacher: " in text and "of 12 drawn drones finish and stop" in text
    run = Run(out)
    run.poll()
    assert [s.name for s in run.stages()] == ["1_teacher", "2_training", "3_policy"]
    assert run.positions()[-1] == run.log().steps[-1] == 30720
    assert run.recordings[-1].steps > 30720
    assert not run.errors
    teacher = run.recordings[0]
    swarm = run.recordings[-1]
    assert teacher.info["teacher"] and swarm.info["swarm"]
    assert len(teacher.laps) == len(swarm.laps) == 5
    planned = plan_path(load_course(COURSE), load_drone(X500).profile).polyline()
    for recording in run.recordings:
        np.testing.assert_allclose(recording.paths[0], planned, atol=5e-5)
    # The policy, in its world: what it flies is what was said.
    agent = Agent.load(out / train.POLICY_FILE)
    world = world_of(agent)
    assert world.drone.name == "X500" and world.course.name == "First course"
    assert world.stop == StopAfterFinish()
    assert world.realism == teacher_lab(load_drone(X500))
    again = evaluate_drawn(agent, world.course, 12, MEASURE_SEED, **world.env_kwargs())
    assert f"The policy: {100 * again.success_rate:.1f} % of 12" in text
    np.testing.assert_array_equal(
        [lap.lap_time for lap in swarm.laps], np.round(again.lap_times[:5], 4)
    )
    assert f"python -m tribuna {out}" in text


def test_what_is_not_trained_is_said(tmp_path):
    said = []
    # A drone file given as the course.
    assert train.run(X500, COURSE, tmp_path / "a", say=said.append) == 1
    assert said[-1] == "Not trained: give a course file, then a drone file."
    # A file that cannot be read.
    broken = tmp_path / "broken.yaml"
    broken.write_text("gates: [", encoding="utf-8")
    assert train.run(broken, X500, tmp_path / "b", say=said.append) == 1
    assert said[-1] == "Not trained: see the errors above."
    # A folder that holds a run.
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "log.csv").write_text("", encoding="ascii")
    assert train.run(COURSE, X500, tmp_path / "c", say=said.append) == 1
    assert "holds an earlier run" in said[-1]
    # A course the teacher cannot fly, though the drone fits its gates level
    # and centred: the last gate's round opening (radius 0.46 m) leaves the
    # sphere of the X500's reach (0.392 m) less than the margin and a half
    # spacing (0.075 m).
    data = yaml.safe_load(COURSE.read_text(encoding="utf-8"))
    data["gates"][-1]["radius"] = 0.46
    narrow = tmp_path / "narrow.yaml"
    narrow.write_text(yaml.safe_dump(data), encoding="utf-8")
    assert train.run(narrow, X500, tmp_path / "d", say=said.append) == 1
    assert said[-2].startswith("refused: gates[3]: a sphere of the drone's reach")
    assert said[-1] == "Not trained: the automatic teacher cannot fly this course."
    assert not (tmp_path / "d").exists()


@pytest.mark.parametrize(
    "argv, message",
    [
        (["--workers", "5"], "must divide 96"),
        (["--workers", "0"], "must divide 96"),
        (["--steps", "0"], "--steps must be >= 1"),
        (["--swarm", "-1"], "--swarm"),
    ],
)
def test_the_command_line_refuses(capsys, argv, message):
    with pytest.raises(SystemExit):
        main(["train", str(COURSE), str(X500), *argv])
    assert message in capsys.readouterr().err


def test_the_command_line_runs_it(monkeypatch, tmp_path):
    calls = []

    def fake(*args):
        calls.append(args)
        return 0

    monkeypatch.setattr(train, "run", fake)
    out = tmp_path / "x"
    argv = ["train", str(COURSE), str(X500), "--steps", "3e6", "--out", str(out)]
    assert main([*argv, "--workers", "4", "--swarm", "16", "--seed", "2"]) == 0
    assert calls == [(COURSE, X500, out, 3_000_000, 4, 16, 2)]
    assert main(argv) == 0
    assert calls[-1] == (COURSE, X500, out, 3_000_000, None, 64, 0)
