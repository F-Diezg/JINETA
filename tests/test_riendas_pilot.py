"""The pilot (riendas.pilot): the reference engine flown by a trained policy
through the pilot, from samples of its state, gives the environment's lap;
the pilot acts every 0.02 s whatever the samples' rate; it ends a lap as the
referee and the environment do (finish, crash, time limit, the stop after the
finish), gives up on a drone upside down or on samples that stop arriving, and
records the flight as a lap the viewer reads."""

from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.core import quaternion
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.doma.policy import Agent
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.control import RatePilot
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.profiles import (
    IRIS,
    IRIS_LANDING_GEAR,
    IRIS_RATE_GAINS,
    MULTIROTOR_PROFILES,
)
from jineta.jinete.px4 import normalized_thrust
from jineta.picadero.env import CourseEnv
from jineta.picadero.finish import StopAfterFinish
from jineta.picadero.recording import (
    Recording,
    drone_shape,
    read_recording,
    write_recording,
)
from jineta.picadero.training import fly
from riendas.pilot import HOLD, KILL, LAND, Pilot, Safety

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
PHASE_11 = Agent.load(ROOT / "policies" / "first_course.npz")
DT = 0.01
START = COURSE.start_state(resting_height(IRIS_LANDING_GEAR, IRIS.mass))


def reference_flight(pilot: Pilot, dt: float = DT, t_end: float = 31.0):
    """The reference engine (Multirotor on its gear, RatePilot) flown by the
    pilot from its true state, sampled every physics step: each sample goes to
    the pilot right after its step (as the environment's referee sees it), and
    its newest command is held by the rate loop. Returns (times, states)."""
    vehicle = Multirotor(IRIS, contact=GroundContact(IRIS_LANDING_GEAR))
    rate_pilot = RatePilot(vehicle, IRIS_RATE_GAINS, dt, landed=True)
    pilot.update(0.0, START)

    def pre_step(t, y):
        command = pilot.command
        rate_pilot.thrust_command = command.force
        rate_pilot.rate_command = command.rates
        rate_pilot(t, y)

    def stop(t, y):
        pilot.update(t, y)
        return pilot.done

    return run(
        vehicle.derivative,
        START,
        dt,
        t_end,
        stop=stop,
        pre_step=pre_step,
        post_step=normalize_attitude,
    )


def test_the_reference_engine_through_the_pilot_flies_the_environments_lap():
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1), record=True)
    flight = lap["flights"][0]
    pilot = Pilot(PHASE_11, COURSE)
    reference_flight(pilot)
    assert pilot.status == "finished" and lap["status"][0] == 1
    assert pilot.ending == HOLD
    assert pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-9)
    assert pilot.lap_time == pytest.approx(3.23, abs=0.01)
    assert pilot.clearance == pytest.approx(lap["clearance"][0], abs=1e-6)
    recorded = pilot.lap()
    np.testing.assert_allclose(recorded.times, flight["times"], atol=1e-9)
    np.testing.assert_allclose(recorded.positions, flight["states"][:, 0:3], atol=1e-6)
    np.testing.assert_allclose(recorded.attitudes, flight["states"][:, 6:10], atol=1e-6)
    np.testing.assert_allclose(recorded.pass_times, lap["pass_times"][0], atol=1e-9)


def test_commands_are_the_envelopes_and_pxs_normalised_thrust():
    pilot = Pilot(PHASE_11, COURSE)
    command = pilot.update(0.0, START)
    force, rates = pilot.limits.commands(command.action[None, :])
    assert command.force == force[0]
    np.testing.assert_array_equal(command.rates, rates[0])
    assert command.thrust == pytest.approx(
        normalized_thrust(command.force, IRIS), rel=1e-12
    )
    assert 0.1 - 1e-12 <= command.thrust <= 0.9 + 1e-12
    np.testing.assert_array_equal(pilot.previous_action, command.action)


def test_the_policy_acts_every_period_whatever_the_samples():
    # Samples every 4 ms with a jitter, from t = 7 s on another clock: the
    # policy acts on the first sample at or after each multiple of 0.02 s.
    rng = np.random.default_rng(0)
    pilot = Pilot(PHASE_11, COURSE)
    times = 7.0 + np.cumsum(np.full(300, 0.004) + rng.uniform(0, 0.001, 300))
    times = np.concatenate([[7.0], times])
    acted = [t for t in times if pilot.update(t, START) is not None]
    clocks = np.array(acted) - 7.0
    expected = np.arange(len(clocks)) * 0.02
    assert np.all(clocks >= expected - 1e-9)
    assert np.all(clocks < expected + 0.006)
    # An old sample, or one seen already, changes nothing.
    assert pilot.update(times[-1], START) is None
    assert pilot.update(times[3], START) is None


def lifted(height: float = 1.0) -> np.ndarray:
    state = START.copy()
    state[2] = -height
    return state


def test_a_touch_ends_the_flight_and_kills_the_motors():
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, START)
    pilot.update(0.5, lifted())  # airborne
    into_wall = lifted()
    into_wall[0] = -0.5  # behind the wall x = 0
    pilot.update(0.6, into_wall)
    assert pilot.status == "crashed" and pilot.ending == KILL
    assert pilot.crash_kind == "room"
    assert np.isnan(pilot.lap_time)
    assert 0.5 <= pilot.crash_time <= 0.6
    assert pilot.update(0.7, lifted()) is None  # nothing after the end
    lap = pilot.lap()
    assert lap.status == "crashed" and lap.crash_kind == "room"


def test_the_floor_after_take_off_is_a_crash():
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, START)
    pilot.update(1.0, lifted(0.5))
    landed = START.copy()
    landed[2] += 0.01  # the gear 1 cm into the floor
    pilot.update(1.5, landed)
    assert pilot.status == "crashed" and pilot.crash_kind == "floor"


def test_the_time_limit_holds():
    pilot = Pilot(PHASE_11, COURSE)
    for t in np.arange(0.0, COURSE.time_limit + 0.05, 0.01):
        pilot.update(float(t), lifted())
    assert pilot.status == "timeout" and pilot.ending == HOLD
    assert pilot.lap().status == "timeout"


def test_upside_down_is_aborted():
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, lifted())
    rolled = lifted()
    rolled[6:10] = quaternion.from_euler(np.radians(115.0), 0.0, 0.0)
    pilot.update(0.01, rolled)
    assert pilot.status == "aborted" and pilot.ending == KILL
    assert "115" in pilot.reason
    # Within the limit (phase 11's lap reaches 84.5 deg) it flies on.
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, lifted())
    rolled[6:10] = quaternion.from_euler(np.radians(100.0), 0.0, 0.0)
    pilot.update(0.01, rolled)
    assert pilot.status == "flying"


def test_samples_that_stop_arriving():
    pilot = Pilot(PHASE_11, COURSE, safety=Safety(stale_after=0.1))
    pilot.update(0.0, START)
    pilot.update(0.02, START)
    assert not pilot.expired(0.11)
    assert pilot.expired(0.1201)
    assert pilot.status == "aborted" and pilot.ending == LAND
    assert pilot.update(0.13, START) is None
    assert pilot.lap().status == "timeout"


def test_the_stop_after_the_finish_as_the_environment_judges_it():
    # Phase 11's policy given the finish flag (widened: the flag changes
    # nothing it does) crosses the last gate fast and must then stop; the
    # environment and the pilot on the reference engine end it the same way.
    agent = PHASE_11.widened(1)
    agent.info = {**PHASE_11.info, "stop": True}
    lap = fly(agent, CourseEnv(COURSE, n=1, stop=StopAfterFinish()), record=True)
    pilot = Pilot(agent, COURSE)
    reference_flight(pilot)
    assert (
        pilot.status
        == {1: "finished", 2: "crashed", 3: "timeout"}[int(lap["status"][0])]
    )
    assert len(pilot.referee.passes) == len(COURSE.gates)
    assert pilot.lap().duration == pytest.approx(
        lap["flights"][0]["times"][-1], abs=1e-9
    )
    if pilot.status == "crashed":
        assert pilot.crash_time == pytest.approx(lap["crash_time"][0], abs=1e-9)


def test_a_lap_for_the_viewer(tmp_path):
    pilot = Pilot(PHASE_11, COURSE)
    reference_flight(pilot)
    lap = pilot.lap("pilot, reference engine")
    recording = Recording(
        steps=int(PHASE_11.info["steps"]),
        courses=(COURSE,),
        shape=drone_shape(MULTIROTOR_PROFILES["iris"]),
        laps=(lap,),
        info={"flown_by": "riendas.pilot"},
    )
    path = write_recording(tmp_path, "pilot", recording)
    back = read_recording(path).laps[0]
    assert back.status == "finished" and back.gates == len(COURSE.gates)
    assert back.lap_time == pytest.approx(pilot.lap_time, abs=1e-4)


def test_bad_settings():
    with pytest.raises(ValueError, match="period"):
        Pilot(PHASE_11, COURSE, period=0.0)
    with pytest.raises(ValueError, match="margin"):
        Pilot(PHASE_11, COURSE, margin=-0.1)
    with pytest.raises(ValueError, match="max_tilt"):
        Safety(max_tilt=0.0)
    with pytest.raises(ValueError, match="stale_after"):
        Safety(stale_after=0.0)
    with pytest.raises(ValueError, match="nothing flown"):
        Pilot(PHASE_11, COURSE).lap()


def test_an_old_sample_is_not_judged():
    # A sample older than the last one (UDP can reorder) would put the drone
    # back in time: inside the wall here; it is ignored.
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, START)
    pilot.update(0.5, lifted())
    into_wall = lifted()
    into_wall[0] = -0.5
    assert pilot.update(0.3, into_wall) is None
    assert pilot.status == "flying"


def test_the_clearance_leaves_out_the_start_as_fly_does():
    # `fly` measures the closest approach after every step, not at the start.
    near = lifted()
    near[0] = 0.45  # the hitbox reaches 0.38 m: ~7 cm from the wall x = 0
    far = lifted()
    far[0] = 2.0
    pilot = Pilot(PHASE_11, COURSE)
    pilot.update(0.0, near)
    pilot.update(0.02, far)
    margins = pilot.referee.monitor.margins(far)[:-1]
    assert pilot.clearance == pytest.approx(np.min(margins), abs=1e-12)
    assert pilot.clearance > 0.5
