"""The world an agent was trained in (picadero.world, phase 15): a realism and
a world written down and read back exactly; kept in an agent's file; an agent
of phases 11-14b still read by its label; a realism made for a drone; a
training of the X500 keeps its course, its drone and its realism, records its
shape, and is flown again in them by the examples, `riendas` and the
stand-in, whose lap through the network is the environment's."""

import dataclasses
import json
import socket
from pathlib import Path

import numpy as np
import pytest

from examples.iris_course import COURSE_FILE
from jineta.atalaya.estimator import Sensors
from jineta.campo.course import course_to_dict, load_course
from jineta.doma.policy import Agent
from jineta.doma.ppo import PPOSettings
from jineta.jinete.px4 import PX4RateParams
from jineta.picadero.courses import CourseRanges
from jineta.picadero.drone import IRIS_DRONE, load_drone
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.randomization import NARROWED, Randomization
from jineta.picadero.realism import (
    IDEAL,
    LAB,
    PX4_LAB,
    RANDOMISED_LAB,
    RANDOMISED_PX4_LAB,
    Realism,
)
from jineta.picadero.recording import read_recording, recording_files
from jineta.picadero.training import (
    LAPS_FOLDER,
    VALIDATION_SEED,
    fly,
    random_courses,
    train,
    train_random,
)
from jineta.picadero.world import (
    WORLD_KEY,
    World,
    realism_for,
    realism_from_dict,
    realism_to_dict,
    world_from_dict,
    world_info,
    world_of,
    world_to_dict,
)

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(COURSE_FILE)
SHORT = dataclasses.replace(COURSE, time_limit=3.0)
X500 = load_drone(ROOT / "drones" / "x500.yaml")
PHASE_11 = Agent.load(ROOT / "policies" / "first_course.npz")
PX4_POLICY = Agent.load(ROOT / "policies" / "px4_course.npz")
CUSTOM = Realism(
    motor_lag=True,
    sensors=Sensors(gyro_bias=0.01, mocap_delay=0.01),
    latency=0.015,
    randomization=Randomization(mass=(0.8, 1.3), latency=(0.0, 0.01)),
    autopilot=PX4RateParams(k=(1.1, 0.9, 1.0), gyro_cutoff=30.0),
)


# ---- written down and read back ------------------------------------------------


@pytest.mark.parametrize(
    "realism", [IDEAL, LAB, RANDOMISED_LAB, PX4_LAB, RANDOMISED_PX4_LAB, CUSTOM]
)
def test_a_realism_through_json_is_the_same(realism):
    data = json.loads(json.dumps(realism_to_dict(realism)))
    assert realism_from_dict(data) == realism


def test_a_world_through_json_is_the_same():
    realism = realism_for(X500, RANDOMISED_PX4_LAB)
    world = World(COURSE, X500, realism, StopAfterFinish(window=2.0), 4)
    again = world_from_dict(json.loads(json.dumps(world_to_dict(world))))
    assert course_to_dict(again.course) == course_to_dict(COURSE)
    assert again.drone.same_as(X500)
    assert again.realism == realism
    assert again.stop == StopAfterFinish(window=2.0)
    assert again.nearest == 4
    assert world_from_dict(world_to_dict(World(None))).course is None


def test_an_agent_keeps_its_world_in_its_file(tmp_path):
    agent = Agent.load(ROOT / "policies" / "first_course.npz")
    world = World(COURSE, X500, CUSTOM, None, 0)
    agent.info.update(world_info(world))
    agent.save(tmp_path / "agent.npz")
    loaded = world_of(Agent.load(tmp_path / "agent.npz"))
    assert loaded.drone.same_as(X500) and loaded.realism == CUSTOM
    other = dataclasses.replace(COURSE, name="Another")
    assert world_of(Agent.load(tmp_path / "agent.npz"), other).course is other


def test_the_agents_of_phases_11_to_14b_are_read_by_their_label():
    world = world_of(PHASE_11, COURSE)
    assert world.course is COURSE and world.drone is IRIS_DRONE
    assert world.realism is IDEAL and world.stop is None and world.nearest == 0
    world = world_of(PX4_POLICY, COURSE)
    assert world.realism is RANDOMISED_PX4_LAB
    with pytest.raises(ValueError, match="keeps no course: give one"):
        world_of(PHASE_11)
    stopping = Agent.load(ROOT / "policies" / "first_course.npz")
    stopping.info.update(realism="motor lag, sensors, randomised, stop", stop=True)
    stopping.info["nearest"] = 4
    world = world_of(stopping, COURSE)
    assert world.stop == StopAfterFinish() and world.nearest == 4
    assert world.realism is RANDOMISED_LAB


# ---- a realism for a drone -----------------------------------------------------------


def test_a_realism_for_a_drone_takes_its_ranges_and_its_px4_where_used():
    assert realism_for(X500, IDEAL) == IDEAL
    assert realism_for(X500, LAB) == LAB  # draws nothing, Jineta's loop
    assert realism_for(X500, PX4_LAB) == dataclasses.replace(LAB, autopilot=X500.px4)
    mine = realism_for(X500, RANDOMISED_LAB)
    assert mine.randomization == X500.ranges == NARROWED and mine.autopilot is None
    mine = realism_for(X500, RANDOMISED_PX4_LAB)
    assert mine.autopilot == X500.px4 != PX4RateParams()
    nominal = World(COURSE, X500, mine).nominal()
    assert nominal.realism.randomization is None
    assert nominal.realism.latency == 0.02 and nominal.realism.autopilot == X500.px4


# ---- a training of the X500 ---------------------------------------------------------

# Over PX4's loop (the X500's own), its motor lag, 20 ms of latency in all: the
# stand-in can play every part of it.
X500_LAB = realism_for(
    X500, Realism(motor_lag=True, latency=0.02, autopilot=PX4RateParams())
)


@pytest.fixture(scope="module")
def x500_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("x500")
    settings = PPOSettings(rollout_steps=32, minibatch_size=128, epochs=2)
    agent, _ = train(
        SHORT, 2 * 32 * 8, out, n=8, seed=3, settings=settings, evaluate_every=1,
        margin=0.0, realism=X500_LAB, drone=X500,
    )  # fmt: skip
    return out, agent


def test_a_trained_agent_keeps_its_course_drone_and_realism(x500_run):
    out, _ = x500_run
    for name in ("best.npz", "last.npz"):
        loaded = Agent.load(out / name)
        assert loaded.info["drone"] == "X500"
        world = world_of(loaded)
        assert course_to_dict(world.course) == course_to_dict(SHORT)
        assert world.drone.same_as(X500)
        assert world.realism == X500_LAB and world.stop is None


def test_its_recordings_draw_the_x500_and_keep_no_world(x500_run):
    out, _ = x500_run
    recording = read_recording(recording_files(out / LAPS_FOLDER)[-1])
    hubs = [rotor.position for rotor in X500.profile.params.rotors]
    np.testing.assert_allclose(recording.shape.rotors, hubs, atol=1e-4)
    assert WORLD_KEY not in recording.info and recording.info["drone"] == "X500"


def recorded_lap_is_flown_by(out: Path, env_kwargs: dict, course) -> None:
    """The first lap of a training's last recording (the mean action's) is
    the one its agent flies with these keywords."""
    path = recording_files(out / LAPS_FOLDER)[-1]
    recording = read_recording(path)
    agent = Agent.load(out / "agents" / f"{path.stem}.npz")
    lap = fly(agent, CourseEnv(course, n=1, **env_kwargs), record=True)
    flight = lap["flights"][0]
    np.testing.assert_allclose(
        recording.laps[0].positions, flight["states"][:, :3], atol=1e-4
    )


def test_the_training_flew_the_x500(x500_run):
    out, _ = x500_run
    recorded_lap_is_flown_by(out, {"profile": X500.profile, "realism": X500_LAB}, SHORT)
    with pytest.raises(AssertionError):  # not the Iris
        recorded_lap_is_flown_by(out, {"realism": X500_LAB}, SHORT)


def test_flown_again_in_its_world_it_flies_as_in_training(x500_run):
    """The environment built from the agent's world is the training's: the
    same lap as an environment built by hand with the X500 and its lab."""
    _, agent = x500_run
    world = world_of(agent)
    mine = fly(agent, CourseEnv(world.course, n=1, **world.env_kwargs()), record=True)
    by_hand = fly(
        agent, CourseEnv(SHORT, n=1, profile=X500.profile, realism=X500_LAB),
        record=True,
    )  # fmt: skip
    np.testing.assert_array_equal(mine["states"], by_hand["states"])


def test_a_random_course_training_keeps_its_drone(tmp_path):
    settings = PPOSettings(rollout_steps=16, minibatch_size=64, epochs=1)
    agent, _ = train_random(
        16 * 8, tmp_path, k=2, n=4, renew_every=10, settings=settings,
        ranges=CourseRanges(time_limit=3.0), validation=2, evaluate_every=1,
        drone=X500,
    )  # fmt: skip
    world = world_of(agent)
    assert world.course is None and world.drone.same_as(X500)
    assert world.nearest == 4
    # Its validation laps were flown by the X500.
    validation = random_courses(2, VALIDATION_SEED, CourseRanges(time_limit=3.0))
    kwargs = {"profile": X500.profile, "nearest": 4}
    recorded_lap_is_flown_by(tmp_path, kwargs, validation[0])
    recording = read_recording(recording_files(tmp_path / LAPS_FOLDER)[-1])
    assert len(recording.shape.rotors) == 4
    np.testing.assert_allclose(
        recording.shape.rotors[0], X500.profile.params.rotors[0].position, atol=1e-4
    )


# ---- flown again by the examples, riendas and the stand-in -----------------------


def test_record_agent_flies_its_world(x500_run, tmp_path):
    from examples.record_agent import main

    out, _ = x500_run
    path = main([str(out / "best.npz"), "--out", str(tmp_path / "replay")])
    recording = read_recording(path)
    assert recording.courses[0].name == SHORT.name
    np.testing.assert_allclose(
        recording.shape.rotors[1], X500.profile.params.rotors[1].position, atol=1e-4
    )


def test_sensitivity_flies_the_drones_drawn_around_its_drone(x500_run, capsys):
    from examples.sensitivity import MEASURE_SEED, drawn_drones, main

    out, _ = x500_run
    main(["--agent", str(out / "best.npz"), "--drones", "6", "--px4-loop"])
    printed = capsys.readouterr().out
    assert "X500, PX4's rate loop" in printed
    assert "randomised (narrowed), PX4 rate loop" in printed
    # The thrust-to-weight ratios drawn around the X500's 1.69, not the Iris's.
    drawn = drawn_drones(
        realism_for(X500, RANDOMISED_PX4_LAB), MEASURE_SEED, 6, X500.profile.params
    )
    edges = np.quantile(drawn["thrust / weight"], [0.0, 1 / 3, 2 / 3, 1.0])
    row = next(line for line in printed.splitlines() if "thrust / weight" in line)
    assert " | ".join(f"{e:.3g}" for e in edges) in row


def test_riendas_flies_an_agent_in_its_world(x500_run):
    from riendas.__main__ import agent_world

    _, agent = x500_run
    world = agent_world(agent)
    assert world.drone.same_as(X500) and world.course.name == SHORT.name
    old = agent_world(PHASE_11)
    assert old.course.name == "First course" and old.drone is IRIS_DRONE
    assert agent_world(PHASE_11, str(COURSE_FILE)).course.name == "First course"


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_through_the_stand_in_its_lap_is_the_environments(x500_run):
    """The stand-in playing the agent's world (the X500, PX4's loop as the
    X500's, its motor lag, 20 ms in all) flies the agent's lap as the
    environment does, over a real UDP link."""
    pytest.importorskip("pymavlink")
    from riendas.mavlink import Link, OffboardFlight
    from riendas.pilot import Pilot
    from riendas.standin import stand_in_for

    _, agent = x500_run
    world = world_of(agent)
    lap = fly(agent, CourseEnv(world.course, n=1, **world.env_kwargs()), record=True)
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = stand_in_for(world, f"udpout:127.0.0.1:{port}")
    pilot = Pilot(agent, world.course, world.drone.profile)
    flight = OffboardFlight(
        link, pilot, clock=lambda: stand_in.time, sleep=stand_in.advance
    )
    try:
        flight.run()
    finally:
        link.close()
        stand_in.close()
    assert stand_in.profile is world.drone.profile
    assert stand_in.rate_pilot.px4 == X500.px4
    status = {1: "finished", 2: "crashed", 3: "timeout"}[int(lap["status"][0])]
    assert pilot.status == status
    if status == "crashed":
        assert pilot.crash_time == pytest.approx(lap["crash_time"][0], abs=1e-3)
    elif status == "finished":
        assert pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-4)
    # The path: where the environment's drone was at each of its steps, the
    # stand-in's was (2e-7 m here: the estimate travels as float32).
    mine = lap["flights"][0]
    theirs = pilot.lap()
    positions = np.array(
        [
            np.interp(mine["times"], theirs.times, theirs.positions[:, k])
            for k in range(3)
        ]
    ).T
    keep = mine["times"] <= theirs.times[-1]
    assert np.sum(keep) > 100
    np.testing.assert_allclose(positions[keep], mine["states"][keep, :3], atol=1e-5)


def test_the_stand_in_plays_an_agents_lab_and_only_it(x500_run, monkeypatch, capsys):
    pytest.importorskip("pymavlink")
    from riendas import standin

    out, _ = x500_run
    address = f"udpout:127.0.0.1:{free_port()}"
    base = ["standin", "--agent", str(out / "best.npz"), "--address", address]
    monkeypatch.setattr("sys.argv", [*base, "--seconds", "0.05"])
    standin.main()
    printed = capsys.readouterr().out
    assert SHORT.name in printed
    for effect in ("motor lag", "latency 20 ms", "PX4's rate loop"):
        assert effect in printed
    monkeypatch.setattr("sys.argv", [*base, "--lab"])
    with pytest.raises(SystemExit):
        standin.main()
