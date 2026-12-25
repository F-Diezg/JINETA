"""The hover before the lap (riendas.hover, phase 20, step 5): PX4's hover thrust
filter against PX4's own, compiled; the flight through the stand-in, which finds
the hover thrust of a drone the pilot knows nothing of within 0.5 %, whatever it
weighs, and lands; what it refuses to call a measure; a policy that needs the
number is not flown without it, nor with one it was not trained for."""

import dataclasses
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymavlink")

from jineta.campo.course import course_from_dict, course_to_dict, load_course
from jineta.core.environment import GRAVITY
from jineta.doma.policy import Agent
from jineta.jinete.px4 import hover_thrust
from jineta.picadero.drone import load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.schedule import thrust_span
from jineta.picadero.teacher import teacher_lab
from jineta.picadero.world import World, world_info, world_of
from riendas.hover import (
    HoverPilot,
    HoverThrustEstimator,
    check_hover_thrust,
    hover_range,
)
from riendas.mavlink import Link, OffboardFlight
from riendas.pilot import KILL, LAND, Command, Pilot
from riendas.standin import StandIn, stand_in_for

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
X500 = load_drone(ROOT / "drones" / "x500.yaml")
IRIS = load_drone(ROOT / "drones" / "iris.yaml")


def world(drone=X500, thrust=True) -> World:
    return World(COURSE, drone, teacher_lab(drone, thrust))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fly(pilot, own: World, hover=None, after=0.0, seed=0):
    """A pilot through the stand-in playing `own` (nothing drawn) with this
    hover thrust, step by step; the stand-in `after` seconds more."""
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = stand_in_for(
        own.nominal(), f"udpout:127.0.0.1:{port}", hover_thrust=hover, seed=seed
    )
    flight = OffboardFlight(
        link, pilot, clock=lambda: stand_in.time, sleep=stand_in.advance
    )
    try:
        flight.run()
        end = stand_in.time + after
        while stand_in.time < end:
            stand_in.advance(0.01)
    finally:
        link.close()
        stand_in.close()
    return stand_in


# ---- the filter --------------------------------------------------------------------


def test_the_filter_is_px4s_step_by_step():
    """The same 400 steps through PX4's `ZeroOrderHoverThrustEkf` (compiled in
    Claude's workspace from PX4 main, 241baa58) and through this one: a noisy
    hover, three outliers, and half way the drone twice as heavy, which PX4
    refuses for a while and then believes."""
    data = np.load(ROOT / "tests" / "data" / "px4_hover_thrust_filter.npz")
    mine = HoverThrustEstimator(float(data["first"]))
    for row, theirs in zip(data["inputs"], data["outputs"], strict=True):
        mine.update(*row)
        assert mine.hover_thrust == pytest.approx(theirs[0], rel=2e-6)
        assert mine.variance == pytest.approx(theirs[1], rel=1e-5)
        assert mine.acceleration_variance == pytest.approx(theirs[2], rel=1e-5)
        assert mine.innovation_ratio == pytest.approx(theirs[3], rel=1e-3, abs=1e-6)
    assert np.sum(data["outputs"][:, 3] >= 1.0) > 5  # some were refused
    assert np.sum(np.diff(data["outputs"][:, 1]) > 1e-6) > 2  # and it opened up


def test_the_filter_finds_a_drone_that_climbs():
    """0.7 of the thrust and climbing at g / 6: it hovers at 0.6."""
    estimator = HoverThrustEstimator(0.5)
    for _ in range(200):
        estimator.update(0.05, GRAVITY / 6.0, 0.7)
    assert estimator.hover_thrust == pytest.approx(0.6, abs=1e-3)


# ---- the flight --------------------------------------------------------------------


@pytest.mark.parametrize("drone", [X500, IRIS], ids=["x500", "iris"])
@pytest.mark.parametrize("place", [0.0, 0.5, 1.0])
def test_it_finds_what_the_drone_weighs_and_lands(drone, place):
    """The strongest, a middle and the weakest drone its policy is trained for,
    over PX4's loop with the lab's sensors and latency; the pilot starts from the
    profile's number. (The error, 0.2 %, is what the floor still pushes 1.5 m
    above it.)"""
    own = world(drone)
    low, high = hover_range(own)
    true = low + place * (high - low)
    pilot = HoverPilot(own)
    stand_in = fly(pilot, own, true, after=6.0)
    assert pilot.status == "finished" and pilot.ending == LAND
    assert pilot.hover_thrust == pytest.approx(true, rel=0.005)
    assert pilot.filter.hover_thrust == pytest.approx(true, rel=0.01)
    assert not stand_in.armed  # landed and disarmed by itself
    away = stand_in.state[0:2] - pilot.start[0:2]
    assert np.linalg.norm(away) < 0.1


def hovering(pilot, height, seconds=30.0, wobble=0.0):
    """Feed a pilot a drone that is simply there: at a height above the start,
    level; its vertical speed wobbling."""
    state = pilot.start.copy()
    state[2] = -height
    for k in range(int(seconds / 0.01)):
        t = 0.01 * k
        state[5] = wobble * np.sin(2.0 * np.pi * t / 0.2)
        pilot.update(t, state)
        if pilot.done:
            return t
    return seconds


def test_a_drone_that_never_gets_there_is_not_measured():
    pilot = HoverPilot(world(), limit=5.0)
    hovering(pilot, 0.6)
    assert pilot.status == "timeout" and pilot.ending == LAND
    assert np.isnan(pilot.hover_thrust)


def test_it_measures_only_after_standing_still():
    """There from the start: settles 2 s, then measures 4 s. The thrust it asks
    for is what it gets no answer to: the filter and the balance both read the
    commands. A drone that does not stand still is never measured."""
    pilot = HoverPilot(world())
    ended = hovering(pilot, pilot.height)
    assert ended == pytest.approx(6.0, abs=0.03)
    assert pilot.status == "finished"
    restless = HoverPilot(world(), limit=8.0)
    hovering(restless, restless.height, wobble=0.5)
    assert restless.status == "timeout"


def test_a_drone_pushed_away_is_measured_from_the_beginning():
    """Three seconds in its place, a tenth of a second out of it: it settles and
    is measured all over again."""
    pilot = HoverPilot(world())
    state = pilot.start.copy()
    for k in range(2000):
        t = 0.01 * k
        state[2] = -pilot.height - (0.5 if 3.0 <= t < 3.1 else 0.0)
        pilot.update(t, state)
        if pilot.done:
            break
    assert pilot.status == "finished"
    assert t == pytest.approx(3.1 + 6.0, abs=0.03)


def falling_or_climbing(pilot, true, height, speed, seconds):
    """A drone that only moves up and down, as physics has it: pushed up by g T
    / h, h its true hover thrust, from a height and an upward speed. Returns the
    upward speeds."""
    state = pilot.start.copy()
    z, up, speeds = height, speed, []
    for k in range(int(seconds / 0.001)):
        if k % 10 == 0:
            state[2], state[5] = -z, -up
            pilot.update(0.001 * k, state)
            speeds.append(up)
            if pilot.done:
                break
        thrust = 0.0 if pilot.command is None else pilot.command.thrust
        up += 0.001 * GRAVITY * (thrust / true - 1.0)
        z += 0.001 * up
        if z < -pilot.start[2]:  # standing on the floor
            z, up = float(-pilot.start[2]), max(up, 0.0)
    return np.array(speeds)


def test_the_balance_counts_the_speed_the_drone_gained():
    """Measured for half a second only, while it still slows down from 0.15 m/s
    (gravity's work of 15 ms, 3 % of the time): the balance is the true number
    all the same."""
    pilot = HoverPilot(world(), settle=0.02, measure=0.5)
    falling_or_climbing(pilot, 0.60, pilot.height - 0.03, 0.15, 5.0)
    assert pilot.balance == pytest.approx(0.60, rel=0.002)


def test_it_climbs_gently_and_the_filter_reads_up_as_up():
    pilot = HoverPilot(world())
    speeds = falling_or_climbing(pilot, 0.68, -pilot.start[2], 0.0, 30.0)
    assert pilot.status == "finished"
    assert pilot.hover_thrust == pytest.approx(0.68, rel=0.002)
    assert 0.3 < speeds.max() < 0.7  # asked for 0.5 m/s
    # The filter alone, a drone given 0.7 that climbs ever faster, by g / 6.
    pilot = HoverPilot(world())
    pilot.command = dataclasses.replace(
        Command(0.0, np.zeros(4), 0.0, 0.0, np.zeros(3)), thrust=0.7
    )
    pilot.there = pilot.last_sample = 0.0
    state = pilot.start.copy()
    for k in range(1, 1000):
        state[5] = -GRAVITY / 6.0 * 0.01 * k
        pilot._watch(0.01 * k, state)
        pilot.last_sample = 0.01 * k
    assert pilot.filter.hover_thrust == pytest.approx(0.6, abs=2e-3)


def test_two_measures_that_disagree_are_none():
    pilot = HoverPilot(world())
    pilot._measured(1.05 * pilot.filter.hover_thrust)
    assert pilot.status == "aborted" and pilot.ending == LAND
    assert "do not agree" in pilot.reason and np.isnan(pilot.hover_thrust)
    pilot = HoverPilot(world())
    pilot._measured(1.01 * pilot.filter.hover_thrust)
    assert pilot.status == "finished"


def test_it_watches_the_room_and_the_drone():
    pilot = HoverPilot(world())
    wall = pilot.start.copy()
    pilot.update(0.0, pilot.start)
    wall[0:3] = [0.05, 5.0, -1.5]
    pilot.update(0.01, wall)
    assert pilot.status == "crashed" and pilot.ending == KILL
    pilot = HoverPilot(world())
    over = pilot.start.copy()
    over[2] = -1.5
    pilot.update(0.0, over)
    turned = over.copy()
    turned[6:10] = [0.0, 1.0, 0.0, 0.0]
    pilot.update(0.01, turned)
    assert pilot.ending == KILL and "upside down" in pilot.reason
    pilot = HoverPilot(world())
    pilot.update(0.0, pilot.start)
    assert not pilot.expired(0.05) and pilot.expired(0.2)
    assert pilot.ending == LAND


def test_it_refuses_a_place_with_no_room_above():
    data = course_to_dict(COURSE)
    x, y = COURSE.start_state(0.2)[0:2]
    shelf = {"shape": "box", "center": [x + 0.8, y, -1.5], "size": [0.4, 1.0, 0.2]}
    data["obstacles"] = [*data["obstacles"], shelf]
    low = course_from_dict(data, ways=False)
    with pytest.raises(ValueError, match="no room to hover"):
        HoverPilot(dataclasses.replace(world(), course=low))
    with pytest.raises(ValueError, match="height"):
        HoverPilot(world(), height=0.8)
    with pytest.raises(ValueError, match="needs a course"):
        HoverPilot(dataclasses.replace(world(), course=None))


# ---- a policy that needs it --------------------------------------------------------


def test_the_range_is_what_the_training_shows():
    own = world()
    low, high = hover_range(own)
    env = CourseEnv(COURSE, n=2000, realism=own.realism, profile=X500.profile)
    env.reset(seed=3)
    seen = env.measured_hover_thrust
    assert low <= seen.min() and seen.max() <= high
    weakest, strongest = thrust_span(X500.profile, X500.ranges)
    assert low == pytest.approx(0.97 * 0.9 * GRAVITY / strongest)
    assert high == pytest.approx(1.03 * 0.9 * GRAVITY / weakest)
    assert seen.min() < low + 0.04 and seen.max() > high - 0.08
    assert hover_range(world(thrust=False)) is None
    exact = hover_thrust(X500.profile.params)
    assert hover_range(own.nominal()) == pytest.approx((exact, exact))


def test_a_number_missing_or_out_of_range_is_refused():
    own = world()
    assert check_hover_thrust(own, 0.6) == 0.6
    with pytest.raises(ValueError, match="measure it with --hover"):
        check_hover_thrust(own, None)
    for wrong in (0.45, 0.9, float("nan")):
        with pytest.raises(ValueError, match="outside what this policy"):
            check_hover_thrust(own, wrong)
    assert check_hover_thrust(world(thrust=False), 0.6) is None


@pytest.fixture(scope="module")
def policy(tmp_path_factory):
    """Phase 16's X500 policy with one more input, the hover thrust, that it
    does not use yet: it flies, and it needs the number."""
    agent = Agent.load(ROOT / "policies" / "teacher_x500_first.npz").widened(1)
    own = world_of(agent)
    own = dataclasses.replace(own, realism=teacher_lab(own.drone))
    agent.info.update(world_info(own), hover_thrust=True)
    path = tmp_path_factory.mktemp("policy") / "policy.npz"
    agent.save(path)
    return path


def test_the_pilot_needs_it_and_shows_it_as_given(policy):
    agent = Agent.load(policy)
    own = world_of(agent)
    with pytest.raises(ValueError, match="measure it first"):
        Pilot(agent, own.course, own.drone.profile)
    pilot = Pilot(agent, own.course, own.drone.profile, hover_thrust=0.61)
    seen = []
    act = agent.act
    agent.act = lambda o, rng=None: seen.append(o[0, -1]) or act(o, rng)
    fly(pilot, own, 0.61)
    assert pilot.status == "finished"
    assert set(seen) == {np.float32(0.61)}


def test_the_stand_in_plays_the_drone_it_is_told_to():
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{free_port()}", hover_thrust=0.7)
    params = stand_in.vehicle.params
    assert hover_thrust(params) == pytest.approx(0.7)
    assert params.max_rotor_thrust == stand_in.profile.params.max_rotor_thrust
    stand_in.close()
    with pytest.raises(ValueError, match="hover_thrust"):
        StandIn(COURSE, f"udpout:127.0.0.1:{free_port()}", hover_thrust=1.2)


def test_the_command_line_measures_then_flies(policy, tmp_path, monkeypatch, capsys):
    """`--hover` and then the lap with the number it said, the flights on the
    stand-in's clock; and what is refused before anything flies."""
    import riendas.__main__ as program

    own = world_of(Agent.load(policy))
    flown = []

    def through_the_stand_in(args, pilot):
        flown.append(pilot)
        fly(pilot, own, 0.65)
        return True

    monkeypatch.setattr(program, "fly", through_the_stand_in)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["riendas", "--agent", str(policy), *argv])
        program.main()
        return capsys.readouterr().out

    said = run("--hover")
    assert "Hover thrust 0.64" in said or "Hover thrust 0.65" in said
    command = said.strip().splitlines()[-1].split()
    assert command[-2] == "--hover-thrust"
    value = float(command[-1])
    assert value == pytest.approx(0.65, rel=0.005)
    run("--hover-thrust", command[-1], "--out", str(tmp_path / "laps"))
    assert flown[-1].hover_thrust == value
    for argv, words in (((), "measure it"), (("--hover-thrust", "0.3"), "outside")):
        with pytest.raises(SystemExit, match=words):
            run(*argv)
    assert len(flown) == 2


def test_a_drone_out_of_range_is_said_not_to_be_flown(policy, monkeypatch, capsys):
    import riendas.__main__ as program

    own = world_of(Agent.load(policy))
    monkeypatch.setattr(program, "fly", lambda args, pilot: fly(pilot, own, 0.50))
    argv = ["riendas", "--agent", str(policy), "--hover"]
    monkeypatch.setattr(sys, "argv", argv)
    program.main()
    said = capsys.readouterr().out
    assert "Do not fly the policy" in said and "--hover-thrust" not in said
