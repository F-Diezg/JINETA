"""Course checks of phase 15 (campo.course): every gate's frame clear of the
obstacles and the other frames, its way in and out clear of everything (the
samples on the frame's centre line and in its way checked against the
geometry, the safe side by hand), and a drone on the course: standing on the
start, through every gate level and centred (the Iris's gaps by hand); the
environment refuses a drone that does not fit."""

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.campo.course import (
    CLEAR_WAY,
    SPACING,
    CourseError,
    _frame_samples,
    _way_samples,
    check_fit,
    check_ways,
    course_from_dict,
    course_problems,
    course_to_dict,
    course_yaml,
    draft_course,
    drone_fit,
    load_course,
)
from jineta.campo.gates import CircularGate, RectangularGate
from jineta.jinete.contact import resting_height
from jineta.jinete.profiles import IRIS, IRIS_HITBOX, IRIS_LANDING_GEAR
from jineta.picadero.courses import random_course
from jineta.picadero.env import CourseEnv

ROOT = Path(__file__).resolve().parent.parent
FIRST = ROOT / "courses" / "first_course.yaml"
REST = resting_height(IRIS_LANDING_GEAR, IRIS.mass)

GATES = [
    RectangularGate(np.array([5.0, 5.0, -1.5]), 0.4, 1.6, 1.4, 0.1),
    CircularGate(np.array([9.0, 3.0, -2.0]), -0.7, 0.8, 0.1),
]


def first_data() -> dict:
    return yaml.safe_load(FIRST.read_text(encoding="utf-8"))


def refused(change) -> str:
    data = first_data()
    change(data)
    with pytest.raises(CourseError) as error:
        course_from_dict(data)
    return str(error.value)


# ---- the samples -----------------------------------------------------------------


@pytest.mark.parametrize("gate", GATES)
def test_the_frame_samples_are_on_its_centre_line_and_close_together(gate):
    points, reach = _frame_samples(gate)
    # The middle of a bar (or of the tube) is half its thickness inside it.
    np.testing.assert_allclose(gate.signed_distance(points), -0.05, atol=1e-12)
    gaps = np.linalg.norm(np.diff(np.vstack([points, points[:1]]), axis=0), axis=1)
    assert np.max(gaps) <= SPACING / 2 + 1e-12
    cross = 0.1 / np.sqrt(2) if isinstance(gate, RectangularGate) else 0.05
    assert np.hypot(np.max(gaps) / 2, cross) <= reach + 1e-12
    assert reach <= np.hypot(SPACING / 4, cross) + 1e-12
    # Every point of the frame is within `reach` of a sample: its outer corner.
    corner = gate.center if isinstance(gate, CircularGate) else None
    if corner is None:
        c, s = np.cos(gate.yaw), np.sin(gate.yaw)
        u, v = 0.8 + 0.1, 0.7 + 0.1
        corner = gate.center + np.array([-u * s, u * c, v])
        assert np.min(np.linalg.norm(points - corner, axis=1)) <= reach


@pytest.mark.parametrize("gate", GATES)
def test_the_way_samples_fill_the_opening_in_front_and_behind(gate):
    points = _way_samples(gate)
    local = gate.to_local(points)
    assert np.all(np.abs(local[:, 0]) <= CLEAR_WAY + 1e-12)
    assert np.isclose(local[:, 0].min(), -CLEAR_WAY) and np.isclose(
        local[:, 0].max(), CLEAR_WAY
    )
    shrink = 1.0 - 1e-12  # the samples on the edge, to rounding
    assert all(gate.in_opening(u * shrink, v * shrink) for _, u, v in local)
    # Neighbours along each axis at most SPACING apart.
    for k in range(3):
        values = np.unique(np.round(local[:, k], 9))
        assert np.max(np.diff(values)) <= SPACING + 1e-9


# ---- the gates' frames and ways ----------------------------------------------------


def test_the_first_course_and_random_ones_pass():
    check_ways(load_course(FIRST))
    for seed in range(5):
        check_ways(random_course(np.random.default_rng(seed)))


def test_a_frame_touching_an_obstacle_is_refused():
    def crate_on_the_top_bar(data):  # gate 0: top bar from z = -2.2 to -2.3
        data["obstacles"].append(
            {"shape": "box", "center": [5.0, 5.0, -2.5], "size": [0.3, 0.3, 0.42]}
        )

    assert "gates[0]: its frame touches obstacles[3]" in refused(crate_on_the_top_bar)


def test_frames_touching_each_other_are_refused():
    def overlapping(data):
        data["gates"][1]["center"] = [5.0, 6.75, -1.5]  # beside gate 0

    message = refused(overlapping)
    assert "gates[0]: its frame touches gates[1]'s" in message


def test_an_obstacle_in_the_way_is_refused_on_the_safe_side():
    """A box whose face is 0.45 m in front of gate 0's opening is in its way;
    at 0.5 + 0.06 m (more than the samples' spacing) it is not."""

    def box_ahead(face):
        def change(data):
            data["obstacles"].append(
                {
                    "shape": "box",
                    "center": [5.0 - face - 0.25, 5.0, -1.5],
                    "size": [0.5, 0.4, 0.4],
                }
            )

        return change

    assert "gates[0]: obstacles[3] is in its way (within 0.5 m" in refused(
        box_ahead(0.45)
    )
    data = first_data()
    box_ahead(CLEAR_WAY + SPACING + 0.01)(data)
    course_from_dict(data)


def test_a_thin_pole_between_the_samples_is_still_in_the_way():
    """A pole 2 cm across standing between the samples of gate 0's way (they
    are 5 cm apart): no sample is inside it, but a sample within the spacing
    of it is enough."""

    def pole(data):
        data["obstacles"].append(
            {
                "shape": "cylinder",
                "base": [5.225, 5.025, 0.0],
                "radius": 0.01,
                "height": 4.0,
            }
        )

    assert "gates[0]: obstacles[3] is in its way" in refused(pole)


def test_a_wall_in_the_way_is_refused():
    def against_the_wall(data):
        # A small ring: its frame fits (its reach, 0.4 m, from the end wall)
        # but its way goes 0.5 m past its plane.
        data["gates"][3].update(center=[18.0 - 0.45, 5.0, -1.2], yaw_deg=0)
        data["gates"][3]["radius"] = 0.3

    message = refused(against_the_wall)
    assert "gates[3]: a wall, the floor or the ceiling is in its way" in message


def test_a_gate_in_another_gates_way_is_refused():
    def behind(data):
        data["gates"][1].update(center=[5.0 + 0.4 + 0.9, 5.0, -1.5], yaw_deg=90)

    message = refused(behind)
    assert "gates[0]: gates[1]'s frame is in its way" in message


def test_the_ways_can_be_left_to_a_generators_last_call():
    data = first_data()
    data["gates"][1]["center"] = [5.0, 6.75, -1.5]
    course_from_dict(data, ways=False)  # the frames touch: not checked
    with pytest.raises(CourseError):
        course_from_dict(data)


# ---- a drone on the course ---------------------------------------------------------


def test_the_iris_on_the_first_course_by_hand():
    course = load_course(FIRST)
    fits = drone_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)
    # Standing: its back, 0.28 m behind its centre, 1.5 m from the wall.
    start = fits[0]
    assert start.where == "start" and start.what == "a wall or the ceiling"
    assert start.clearance == pytest.approx(1.5 - IRIS_HITBOX.extent([-1, 0, 0]))
    # Through a rectangle 1.6 m wide: half of it less its rotor's reach to the
    # side, 0.22 m out and a propeller of 0.128 m (0.0025 m thick).
    rotor = np.hypot(0.128, 0.0025)
    assert fits[1].clearance == pytest.approx(0.8 - 0.22 - rotor, abs=1e-12)
    # Through a circle of radius 0.8 m: the rotor's distance from the axis.
    assert fits[2].clearance == pytest.approx(
        0.8 - np.hypot(0.22, 0.023) - rotor, abs=1e-12
    )
    check_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)


def test_a_drone_that_does_not_fit_a_gate_or_its_start():
    small = first_data()
    small["gates"][1]["radius"] = 0.3
    course = course_from_dict(small)
    with pytest.raises(CourseError, match=r"gates\[1\]: the drone does not fit"):
        check_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)
    near = first_data()
    near["obstacles"].append(
        {"shape": "box", "center": [1.5, 5.5, -0.5], "size": [0.6, 0.4, 1.0]}
    )  # its side 0.3 m to the right of the start: the rotors reach 0.35 m
    course = course_from_dict(near)
    reach = IRIS_HITBOX.extent([0, 1, 0]) - 0.3
    with pytest.raises(CourseError, match=f"reaches {reach:.3f} m into obstacles"):
        check_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)


def test_the_start_faces_its_heading_and_minds_the_frames():
    """Facing East, the Iris's left side (rotors 0.35 m out) is to the North:
    a box 0.30 m North of the start touches it, as a box 0.30 m ahead of its
    nose (0.28 m) would not. A ring standing on the floor beside the start,
    0.3 m to its right, touches its rotors."""
    data = first_data()
    data["start"]["yaw_deg"] = 90
    data["obstacles"].append(
        {
            "shape": "box",
            "center": [1.5 + 0.30 + 0.2, 5.0, -0.5],
            "size": [0.4, 0.4, 1.0],
        }
    )
    course = course_from_dict(data)
    reach = IRIS_HITBOX.extent([0, -1, 0]) - 0.30
    with pytest.raises(CourseError, match=f"reaches {reach:.3f} m into obstacles"):
        check_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)
    data = first_data()
    data["gates"][0] = {
        "shape": "circle",
        "center": [1.5, 5.3, -0.5],
        "yaw_deg": 90,
        "radius": 0.4,
        "thickness": 0.1,
    }  # fmt: skip  (its ring's bottom at the floor, beside the right rotors)
    course = course_from_dict(data)
    with pytest.raises(CourseError, match=r"into gates\[0\]'s frame"):
        check_fit(course, IRIS_HITBOX.centers, IRIS_HITBOX.radii, REST)


def test_the_environment_refuses_a_drone_that_cannot_fly_the_lap():
    """A gate whose gap is 3 cm: the environment takes it, but not with the
    training's 5 cm margin."""
    data = first_data()
    rotor = np.hypot(0.128, 0.0025)
    data["gates"][1]["radius"] = float(np.hypot(0.22, 0.023) + rotor + 0.03)
    course = course_from_dict(data)
    CourseEnv(course, n=1)
    with pytest.raises(CourseError, match=r"gates\[1\]: the drone does not fit"):
        CourseEnv(course, n=1, margin=0.05)
    assert copy.deepcopy(data) == data


# ---- a course being drawn (phase 21) ------------------------------------------------


def test_every_problem_is_told_and_the_first_is_the_error():
    """Courses with their parts thrown about: `course_problems` is empty exactly
    when the course is accepted, and starts with the error otherwise."""
    rng = np.random.default_rng(21)
    refused = 0
    for _ in range(60):
        data = first_data()
        for part in rng.choice(7, size=2, replace=False):
            entry = [*data["gates"], *data["obstacles"]][part]
            place = entry.get("center", entry.get("base"))
            place[0] += float(rng.uniform(-6, 6))
            place[1] += float(rng.uniform(-6, 6))
        problems = course_problems(draft_course(data))
        try:
            course_from_dict(data)
            assert problems == []
        except CourseError as error:
            refused += 1
            assert problems[0] == str(error)
    assert 15 < refused < 60


def test_the_problems_of_a_course_by_hand():
    """Three parts wrong at once are three problems: a gate too low (its wall not
    told again as something in its way), two crossed frames told once, a column on
    the start."""
    data = first_data()
    data["gates"][3]["center"][2] = -0.4
    data["gates"][1]["center"] = [5.0, 5.0, -1.5]
    data["obstacles"][0]["base"] = [1.5, 5.0, 0.0]
    problems = course_problems(draft_course(data))
    assert [p.split(" (")[0] for p in problems] == [
        "gates[3]: the frame does not fit in the room",
        "start.position: inside obstacles[0]",
        "gates[0]: its frame touches gates[1]'s",
        "gates[0]: gates[1]'s frame is in its way",
        "gates[1]: gates[0]'s frame is in its way",
    ]


def test_a_draft_may_have_no_gates_but_is_read_as_strictly():
    data = first_data()
    data["gates"] = []
    assert course_problems(draft_course(data)) == [
        "gates: must be a list of at least one gate"
    ]
    with pytest.raises(CourseError, match="at least one gate"):
        course_from_dict(data)
    data["gates"] = [{"shape": "circle", "radius": -1}]
    with pytest.raises(CourseError, match=r"gates\[0\]"):
        draft_course(data)


def test_a_course_written_as_a_file_is_the_same_course():
    data = course_to_dict(load_course(FIRST))
    data["name"] = "Nave: día 2 # no"
    text = course_yaml(data, "# Mine.\n")
    assert text.startswith("# Mine.\n\nname:")
    assert "  size: [18.0, 10.0, 4.0]\n" in text
    assert yaml.safe_load(text) == data
    assert course_to_dict(course_from_dict(yaml.safe_load(text))) == data
