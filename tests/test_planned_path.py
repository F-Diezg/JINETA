"""The teacher's planned path shown with the laps (phase 17, step 3): points
along the path to draw, kept in the recordings of a training from the
teacher and read back, and in a preview with its schedule's lap time, or the
planner's refusal."""

import json

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.picadero.drone import load_drone
from jineta.picadero.plan import DRAWN, plan_path
from jineta.picadero.recording import (
    Recording,
    read_recording,
    recording_from_dict,
    recording_to_dict,
    write_recording,
)
from jineta.picadero.schedule import Budget, plan_words, teacher_schedule
from jineta.picadero.teacher import AutoTeacher
from tests.test_plan import circle, course
from tests.test_recording import COURSE, POLICY
from tribuna.preview import preview

FIRST = load_course("courses/first_course.yaml")
X500 = load_drone("drones/x500.yaml")
IRIS = load_drone("drones/iris.yaml")


def test_the_path_to_draw_runs_its_whole_length_evenly():
    plan = plan_path(FIRST, X500.profile)
    points = plan.polyline()
    np.testing.assert_allclose(points[0], plan.path.points[0], atol=1e-12)
    np.testing.assert_allclose(points[-1], plan.path.points[-1], atol=1e-9)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    # Even in arc length, so the chords are the spacing where the path is
    # straight and a little less where it turns (by less than a millimetre
    # over 5 cm on this course).
    spacing = plan.path.length / (len(points) - 1)
    assert spacing <= DRAWN and spacing > DRAWN * (1 - 1 / len(points))
    assert np.all(steps <= spacing + 1e-6) and np.all(steps > spacing - 1e-3)
    assert np.sum(steps) == pytest.approx(plan.path.length, abs=2e-3)
    # Every drawn point is on the tabulated path (within its 1 cm table).
    gaps = np.linalg.norm(points[:, None, :] - plan.path.points[None], axis=2)
    assert np.max(np.min(gaps, axis=1)) < 0.006
    coarse = plan.polyline(1.0)
    assert len(coarse) == int(np.ceil(plan.path.length)) + 1
    with pytest.raises(ValueError, match="spacing"):
        plan.polyline(0.0)


def test_the_teacher_s_schedule_is_the_one_a_preview_times():
    from jineta.picadero.env import CourseEnv
    from jineta.picadero.realism import RANDOMISED_PX4_LAB
    from jineta.picadero.world import realism_for

    env = CourseEnv(
        FIRST, n=1, realism=realism_for(X500, RANDOMISED_PX4_LAB), profile=X500.profile
    )
    teacher = AutoTeacher(env)
    plan = plan_path(FIRST, X500.profile)
    mine = teacher_schedule(plan, Budget.of(X500))
    assert mine.finish_time == teacher.schedule.finish_time
    assert mine.rest == teacher.schedule.rest
    assert mine.rest == pytest.approx((plan.finish_s + plan.path.length) / 2)


def test_a_recording_keeps_its_paths(tmp_path):
    base = read_recording_of_the_policy()
    path = plan_path(FIRST, X500.profile).polyline()
    recording = Recording(
        base.steps, base.courses, base.shape, base.laps, base.info, (path,)
    )
    written = write_recording(tmp_path, "with", recording)
    back = read_recording(written)
    np.testing.assert_allclose(back.paths[0], path, atol=5e-5)
    assert not back.paths[0].flags.writeable
    data = json.loads(written.read_text(encoding="utf-8"))
    assert len(data["paths"]) == 1 and len(data["paths"][0]) == len(path)
    # Without paths, the file is as before (no key), and reads back none.
    plain = recording_to_dict(base)
    assert "paths" not in plain and recording_from_dict(plain).paths == ()
    # A course without a path.
    none = Recording(base.steps, base.courses, base.shape, base.laps, {}, (None,))
    assert recording_from_dict(recording_to_dict(none)).paths == (None,)
    with pytest.raises(ValueError, match="one per course"):
        Recording(base.steps, base.courses, base.shape, base.laps, {}, (path, path))
    with pytest.raises(ValueError, match="two points"):
        Recording(base.steps, base.courses, base.shape, base.laps, {}, (path[:1],))
    with pytest.raises(ValueError, match="two points"):
        Recording(base.steps, base.courses, base.shape, base.laps, {}, (path[:, :2],))


def read_recording_of_the_policy() -> Recording:
    """A small recording: phase 11's policy on the first course."""
    from jineta.doma.policy import Agent
    from jineta.picadero.drone import IRIS_DRONE
    from jineta.picadero.env import CourseEnv
    from jineta.picadero.recording import drone_shape, laps_from_flight
    from jineta.picadero.training import fly

    agent = Agent.load(POLICY)
    result = fly(agent, CourseEnv(COURSE, n=1), record=True)
    laps = laps_from_flight(result, [0], ["mean action"])
    return Recording(0, (COURSE,), drone_shape(IRIS_DRONE.profile), tuple(laps))


def test_a_preview_has_the_path_and_its_time_or_the_refusal():
    for drone, time in ((X500, "6.55"), (IRIS, "5.73")):
        recording = preview(FIRST, drone)
        (path,) = recording.paths
        np.testing.assert_allclose(
            path, plan_path(FIRST, drone.profile).polyline(), atol=0
        )
        assert f"{time} s for the weakest drawn {drone.name}" in recording.info["plan"]
    behind = {"shape": "box", "center": [10.55, 5.0, -2.0], "size": [0.2, 3.0, 4.0]}
    walled = course([circle(6, 5), circle(10, 5)], [behind], ways=False)
    path, words = plan_words(walled, IRIS)
    assert path is None
    assert words.startswith("refused: no room past the last gate")
    recording = preview(walled, IRIS)
    assert recording.paths == (None,) and recording.info["plan"] == words


def test_a_training_keeps_the_path_it_was_given_in_every_recording(tmp_path):
    """`train(..., path=...)` (as `train_realism --teacher` and the survey
    call it): every evaluation's recording carries the path; without one,
    none."""
    from jineta.picadero.recording import recording_files
    from jineta.picadero.training import LAPS_FOLDER, train
    from tests.test_training import SHORT
    from tests.test_training_record import SETTINGS

    path = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -1.0], [2.0, 0.5, -1.0]])
    for out, given in ((tmp_path / "with", path), (tmp_path / "without", None)):
        train(
            SHORT, 2 * 32 * 8, out, n=8, seed=2, settings=SETTINGS,
            evaluate_every=1, margin=0.0, path=given,
        )  # fmt: skip
        files = recording_files(out / LAPS_FOLDER)
        assert len(files) == 2
        for file in files:
            paths = read_recording(file).paths
            if given is None:
                assert paths == ()
            else:
                np.testing.assert_allclose(paths[0], path, atol=5e-5)
