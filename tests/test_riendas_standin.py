"""The PX4 stand-in made of Jineta (riendas.standin): the whole loop over a
real UDP link, the pilot on one side and the reference engine playing PX4 on
the other, step by step: phase 11's lap is flown as in training, the latency
from a sample to its command is measured, the drone holds after the finish,
lands when the pilot stops hearing it, falls when it is killed, and PX4's own
rules (no offboard mode without setpoints, the failsafe when they stop) are
kept; with PX4's rate loop, a latency and sensors (phase 14b) it flies a
policy in the world it was trained in. Skipped without pymavlink."""

import socket
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymavlink")

from jineta.atalaya.estimator import MOCAP_LAB
from jineta.campo.course import load_course
from jineta.doma.policy import Agent
from jineta.jinete.px4 import PX4RateParams, PX4RatePilot
from jineta.picadero.env import CourseEnv
from jineta.picadero.realism import Realism
from jineta.picadero.training import fly
from riendas.mavlink import (
    MAIN_MODE_AUTO,
    MAIN_MODE_OFFBOARD,
    MAV,
    SUB_MODE_AUTO_LAND,
    SUB_MODE_AUTO_LOITER,
    Link,
    OffboardFlight,
    mavutil,
    windows_safe,
)
from riendas.pilot import Pilot
from riendas.standin import StandIn, summary

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
PHASE_11 = Agent.load(ROOT / "policies" / "first_course.npz")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fly_through(
    after: float = 2.0, standin_kwargs=None, pilot=None, network=None, **kwargs
):
    """A lap of `pilot` (phase 11's by default) through the stand-in, step by
    step (the flight's sleep moves the stand-in's time), then `after` more
    seconds of the stand-in alone. Returns the flight and the stand-in.
    `network` [s]: each of the flight's waits lasts that long instead of what
    it asks, so a command reaches the stand-in about that long after its
    sample (1 ms by default)."""
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}", **(standin_kwargs or {}))
    pilot = pilot or Pilot(PHASE_11, COURSE)

    def sleep(dt: float) -> None:
        if stand_in.time > 60.0:
            raise AssertionError("the flight did not end in 60 s")
        stand_in.advance(dt if network is None else network)

    flight = OffboardFlight(
        link, pilot, clock=lambda: stand_in.time, sleep=sleep, **kwargs
    )
    try:
        flight.run()
        end = stand_in.time + after
        while stand_in.time < end:
            stand_in.advance(0.01)
    finally:
        link.close()
        stand_in.close()
    return flight, stand_in


def test_phase_11s_lap_through_the_network():
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1))
    flight, stand_in = fly_through()
    pilot = flight.pilot
    assert pilot.status == "finished"
    # As in training: every command acts from the sample it answers (sent 1
    # ms later, before the next physics step); the estimate travels as
    # float32, so the lap differs from the environment's by rounding only
    # (2e-7 s here).
    assert pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-4)
    assert pilot.clearance == pytest.approx(lap["clearance"][0], abs=1e-4)
    assert np.median(stand_in.latencies) == pytest.approx(0.001, abs=1e-6)
    # After the finish PX4 holds: the drone slows down in the air.
    assert stand_in.mode == (MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER)
    assert stand_in.armed
    assert -stand_in.state[2] > 0.3
    assert np.linalg.norm(stand_in.state[3:6]) < 2.0
    events = " ".join(stand_in.events)
    assert "mode (6, 0)" in events and "armed" in events
    assert "commands; latency" in summary(stand_in)


def test_with_the_motor_lag_the_lap_changes():
    # The stand-in flies Jineta's effects too: phase 11's policy with the
    # motor lag, as the environment flies it with the lag alone.
    env = CourseEnv(COURSE, n=1, realism=Realism(motor_lag=True))
    lap = fly(PHASE_11, env)
    flight, _ = fly_through(standin_kwargs={"motor_lag": True})
    status = {1: "finished", 2: "crashed", 3: "timeout"}[int(lap["status"][0])]
    assert flight.pilot.status == status
    if status == "finished":
        assert flight.pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-4)


def test_a_crash_kills_and_the_drone_falls():
    class Backwards(Pilot):
        """The policy's thrust with a pitch-up rate: it flies backwards into
        the wall behind the start."""

        def update(self, t, state):
            command = super().update(t, state)
            if command is not None:
                rates = np.array([0.0, 1.0 if self.times[-1] < 0.6 else 0.0, 0.0])
                command = type(command)(
                    command.time, command.action, command.force, 0.6, rates
                )
                self.command = command
            return command

    flight, stand_in = fly_through(after=3.0, pilot=Backwards(PHASE_11, COURSE))
    assert flight.pilot.status in ("crashed", "aborted")
    assert flight.pilot.ending == "kill"
    assert not stand_in.armed and "forced" in " ".join(stand_in.events)
    assert -stand_in.state[2] < 0.2  # back on the floor


def test_silence_lands_and_disarms():
    class Deaf(Pilot):
        """Stops listening 1 s into the lap (the samples are lost)."""

        def update(self, t, state):
            if self.t0 is not None and t - self.t0 > 1.0:
                return None
            return super().update(t, state)

    flight, stand_in = fly_through(after=8.0, pilot=Deaf(PHASE_11, COURSE))
    assert flight.pilot.status == "aborted" and flight.pilot.ending == "land"
    events = " ".join(stand_in.events)
    assert f"mode ({MAIN_MODE_AUTO}, {SUB_MODE_AUTO_LAND})" in events
    assert "landed" in events and not stand_in.armed
    assert -stand_in.state[2] < 0.1


def test_offboard_needs_setpoints_and_falls_back_when_they_stop():
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    try:
        while link.target is None:
            stand_in.advance(0.05)
            link.poll()
        link.set_mode(MAIN_MODE_OFFBOARD)  # no setpoints yet
        stand_in.advance(0.01)
        link.poll()
        assert link.acks[MAV.MAV_CMD_DO_SET_MODE] == MAV.MAV_RESULT_DENIED
        assert stand_in.mode[0] != MAIN_MODE_OFFBOARD
        link.setpoint(0.6, np.zeros(3))
        link.set_mode(MAIN_MODE_OFFBOARD)
        link.arm()
        for _ in range(50):  # 0.5 s climbing at 0.6
            link.setpoint(0.6, np.zeros(3))
            stand_in.advance(0.01)
        assert stand_in.mode[0] == MAIN_MODE_OFFBOARD and stand_in.armed
        assert -stand_in.state[2] > 0.1
        for _ in range(150):  # the setpoints stop: after 1 s, Land
            stand_in.advance(0.01)
        assert stand_in.mode == (MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND)
        assert "offboard lost" in " ".join(stand_in.events)
    finally:
        link.close()
        stand_in.close()


def test_odometry_only_when_asked_and_at_that_rate():
    port = free_port()
    receiver = mavutil.mavlink_connection(
        f"udpin:127.0.0.1:{port}", dialect="common", source_system=255
    )
    windows_safe(receiver)
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    try:
        stand_in.advance(0.5)
        while receiver.recv_match(blocking=False) is not None:
            pass  # heartbeats; the stand-in now knows where to answer
        receiver.mav.command_long_send(
            1, 1, MAV.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
            MAV.MAVLINK_MSG_ID_ODOMETRY, 2e4, 0, 0, 0, 0, 0,
        )  # fmt: skip
        for _ in range(100):  # 1 s
            stand_in.advance(0.01)
        times = []
        while (msg := receiver.recv_match(blocking=False)) is not None:
            if msg.get_type() == "ODOMETRY":
                times.append(msg.time_usec * 1e-6)
        assert len(times) == pytest.approx(50, abs=1)  # 50 Hz
        np.testing.assert_allclose(np.diff(times), 0.02, atol=1e-6)
    finally:
        receiver.close()
        stand_in.close()


def test_python_m_riendas_in_real_time(tmp_path, monkeypatch, capsys):
    # The two programs as the author runs them, here as two threads on the
    # wall clock: the stand-in, and `python -m riendas` flying phase 11's
    # policy through it and recording the lap.
    import sys
    import threading

    from jineta.picadero.recording import read_recording, recording_files
    from riendas.__main__ import main

    port = free_port()
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    thread = threading.Thread(target=stand_in.run, args=(30.0,), daemon=True)
    argv = ["riendas", "--connection", f"udpin:127.0.0.1:{port}"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path)])
    thread.start()
    try:
        main()
    finally:
        stand_in.stop = True
        thread.join()
        stand_in.close()
    # On the wall clock the timing depends on how busy the computer is (in
    # Claude's workspace: the lap in 3.235 s, a command ~4 ms after its
    # sample), so the test checks the plumbing, not the numbers.
    printed = capsys.readouterr().out
    assert "armed in offboard mode: the lap starts" in printed
    assert "Watch it: python -m tribuna" in printed
    (folder,) = list(tmp_path.iterdir())
    (path,) = recording_files(folder / "laps")
    recording = read_recording(path)
    assert recording.info["flown_by"] == "riendas"
    assert recording.laps[0].gates >= 1
    assert len(stand_in.latencies) > 20


def started_stand_in():
    """A stand-in and a link that has its heartbeat."""
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    while link.target is None:
        stand_in.advance(0.05)
        link.poll()
    return link, stand_in


def test_killed_in_the_air_it_falls_freely():
    link, stand_in = started_stand_in()
    try:
        link.setpoint(0.6, np.zeros(3))
        link.set_mode(MAIN_MODE_OFFBOARD)
        link.arm()
        for _ in range(100):  # 1 s climbing at 0.6
            link.setpoint(0.6, np.zeros(3))
            stand_in.advance(0.01)
        assert -stand_in.state[2] > 0.5
        link.disarm(force=True)
        stand_in.advance(0.01)
        v0 = stand_in.state[5]
        for _ in range(20):  # 0.2 s
            stand_in.advance(0.01)
        # The rotors stop: g down, less the little drag of a slow fall.
        np.testing.assert_array_equal(stand_in.vehicle.rotor_speed_command, 0.0)
        assert (stand_in.state[5] - v0) / 0.2 == pytest.approx(9.80665, rel=0.02)
    finally:
        link.close()
        stand_in.close()


def test_arming_puts_the_loops_on_the_ground():
    # After a flight the rate loop is airborne; arming again (on the floor)
    # starts it landed, its integral held, as at the first arming.
    link, stand_in = started_stand_in()
    try:
        stand_in.rate_pilot.landed = stand_in.autopilot.landed = False
        link.arm()
        stand_in.advance(0.01)
        assert stand_in.armed
        assert stand_in.rate_pilot.landed and stand_in.autopilot.landed
    finally:
        link.close()
        stand_in.close()


def test_aligned_to_the_start_in_another_frame():
    # The stand-in reports from where it "booted" (the start, heading 0 of its
    # own north, which is the course's 90 deg): unaligned, the lap would be
    # judged in the wrong place; aligned at the start, it is the same lap.
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1))
    start = Pilot(PHASE_11, COURSE).start
    shifted = {"origin": tuple(start[0:3]), "heading": np.pi / 2}
    flight, _ = fly_through(standin_kwargs=shifted, align=True)
    assert flight.pilot.status == "finished"
    assert flight.pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-4)
    unaligned, _ = fly_through(standin_kwargs=shifted)
    assert unaligned.pilot.status == "crashed"


def test_the_lap_waits_for_the_motors_to_spool_up():
    flight, stand_in = fly_through(spoolup=1.5)
    armed = float(next(e for e in stand_in.events if e.endswith("armed")).split()[0])
    first_sample = flight.pilot.t0
    assert first_sample - armed >= 1.5 - 0.011


# ---- phase 14b: PX4's rate loop, a latency and sensors -------------------------


def test_through_px4s_loop_the_lap_is_the_environments_over_it():
    """With PX4's rate loop the stand-in flies phase 11's policy as the
    environment over PX4's loop does: it crashes, at the same moment and
    place within the float32 rounding of the estimate."""
    px4 = Realism(autopilot=PX4RateParams())
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1, realism=px4), record=True)
    flight, stand_in = fly_through(standin_kwargs={"px4": PX4RateParams()})
    assert isinstance(stand_in.rate_pilot, PX4RatePilot)
    assert flight.pilot.status == "crashed" and lap["status"][0] == 2
    assert flight.pilot.crash_time == pytest.approx(lap["crash_time"][0], abs=1e-3)
    np.testing.assert_allclose(
        flight.pilot.crash_point, lap["crash_point"][0], atol=1e-3
    )


def same_lap(flight, lap) -> None:
    status = {1: "finished", 2: "crashed", 3: "timeout"}[int(lap["status"][0])]
    assert flight.pilot.status == status
    if status == "finished":
        assert flight.pilot.lap_time == pytest.approx(lap["lap_time"][0], abs=1e-4)
    else:
        assert flight.pilot.crash_time == pytest.approx(lap["crash_time"][0], abs=1e-3)


@pytest.mark.parametrize("network", [0.001, 0.004, 0.009])
def test_a_latency_is_the_total_whatever_the_network_takes(network):
    """The stand-in's latency is the time from a sample to the rate loop, the
    network's share included (loose end 64): whether a command takes 1 ms or
    up to 17 ms to arrive (the flight's waits of 9 ms), 20 ms in all make it
    act two physics steps after its sample, as the environment's 20 ms of
    latency do, and the lap is the environment's with that latency."""
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1, realism=Realism(latency=0.02)))
    flight, stand_in = fly_through(standin_kwargs={"latency": 0.02}, network=network)
    assert min(stand_in.latencies) >= network - 1e-6
    assert max(stand_in.latencies) < 0.02
    assert stand_in.late == 0
    same_lap(flight, lap)
    with pytest.raises(ValueError):
        StandIn(COURSE, f"udpout:127.0.0.1:{free_port()}", latency=-0.01)


def test_a_command_later_than_its_latency_is_flown_at_once():
    """With 5 ms in all and 6 ms of network (the flight's waits of 4 ms)
    every command arrives late: each is flown at the next physics step,
    counted, and the summary says so; the lap is the environment's with 10
    ms."""
    lap = fly(PHASE_11, CourseEnv(COURSE, n=1, realism=Realism(latency=0.01)))
    flight, stand_in = fly_through(standin_kwargs={"latency": 0.005}, network=0.004)
    assert np.median(stand_in.latencies) == pytest.approx(0.006, abs=1e-6)
    assert stand_in.late > 100
    assert f"{stand_in.late} arrived after their 5 ms" in summary(stand_in)
    same_lap(flight, lap)


class Setpoint:
    """A SET_ATTITUDE_TARGET as the stand-in reads it (rates and thrust)."""

    type_mask = MAV.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE
    body_roll_rate = body_pitch_rate = body_yaw_rate = 0.0

    def __init__(self, thrust: float, stamp: float) -> None:
        self.thrust = thrust
        self.time_boot_ms = round(1000 * stamp)


def test_each_setpoint_is_due_by_its_own_sample():
    """A setpoint whose stamp is another program's clock (the neutral ones
    before a lap) is held the latency after its arrival; one that answers a
    sample, the latency after that sample. Each is flown when due, in the
    order of their due times, whatever order they arrived in."""
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{free_port()}", latency=0.02)
    try:
        stand_in.advance(2.0)
        stand_in._setpoint(Setpoint(0.3, stamp=50.0))  # due 2.020
        stand_in.advance(0.001)
        stand_in._setpoint(Setpoint(0.4, stamp=1.995))  # due 2.015
        assert [due for due, _, _ in stand_in.pending] == pytest.approx([2.015, 2.02])
        stand_in.advance(0.02)  # the physics steps from 2.000 and 2.010
        assert stand_in.thrust == 0.0 and len(stand_in.pending) == 2
        stand_in.advance(0.01)  # the step from 2.020 flies both, the later last
        assert stand_in.thrust == 0.3 and not stand_in.pending
        assert stand_in.late == 0  # not flying: nothing counted
    finally:
        stand_in.close()


def test_with_sensors_it_reports_the_onboard_estimate():
    """With sensors the ODOMETRY is the estimate of `atalaya.estimator`
    (motion capture and IMU), not the true state, and PX4's loop reads a
    gyro with the sensors' noise."""
    stand_in = StandIn(
        COURSE,
        f"udpout:127.0.0.1:{free_port()}",
        px4=PX4RateParams(),
        sensors=MOCAP_LAB,
        seed=3,
    )
    try:
        assert stand_in.rate_pilot.gyro_noise == pytest.approx(
            MOCAP_LAB.gyro_noise_density / np.sqrt(stand_in.dt)
        )
        stand_in.armed = True
        stand_in.mode = (MAIN_MODE_OFFBOARD, 0)
        stand_in.last_setpoint = np.inf  # no failsafe in this test
        stand_in.thrust, stand_in.rates = 0.6, np.array([0.2, 0.0, 0.0])
        for _ in range(50):
            stand_in.advance(0.01)
        reported = stand_in.reported()
        np.testing.assert_array_equal(reported, stand_in.estimator.estimate[0])
        error = reported[0:3] - stand_in.state[0:3]
        assert 0.0 < np.max(np.abs(error)) < 0.01
    finally:
        stand_in.close()


def test_the_command_line_names_the_lab_it_plays(monkeypatch, capsys):
    from riendas import standin

    monkeypatch.setattr(
        "sys.argv",
        [
            "standin",
            "--lab",
            "--px4-loop",
            "--seconds",
            "0.05",
            "--address",
            f"udpout:127.0.0.1:{free_port()}",
        ],
    )
    standin.main()
    out = capsys.readouterr().out
    for effect in ("motor lag", "ground effect", "sensors", "latency 20 ms"):
        assert effect in out
    assert "PX4's rate loop" in out
