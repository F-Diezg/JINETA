"""MAVLink offboard (riendas.mavlink), against a scripted PX4 on a real UDP
link on this computer: PX4's modes as numbers, its ODOMETRY as a state, and a
whole flight (heartbeats, the estimate asked for, setpoints streamed before
offboard mode and arming, the pilot's commands as SET_ATTITUDE_TARGET, the end
the pilot says: hold, kill, land, or nothing when PX4 left offboard mode).
Skipped without pymavlink."""

import socket
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pymavlink")

from jineta.campo.course import load_course
from jineta.core import quaternion
from jineta.doma.policy import Agent
from jineta.jinete.contact import resting_height
from jineta.jinete.profiles import IRIS, IRIS_LANDING_GEAR
from riendas.mavlink import (
    FORCE_DISARM,
    MAIN_MODE_AUTO,
    MAIN_MODE_OFFBOARD,
    MAV,
    RATES_AND_THRUST,
    SUB_MODE_AUTO_LAND,
    SUB_MODE_AUTO_LOITER,
    Link,
    OffboardError,
    OffboardFlight,
    mavutil,
    px4_custom_mode,
    px4_modes,
    receive,
    state_from_odometry,
    windows_safe,
)
from riendas.pilot import Pilot

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")
PHASE_11 = Agent.load(ROOT / "policies" / "first_course.npz")
START = COURSE.start_state(resting_height(IRIS_LANDING_GEAR, IRIS.mass))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_a_sending_connection_can_receive_before_it_sends():
    # A connection that sends ("udpout", as PX4 and the stand-in) is bound to
    # a free port, so it can receive first: on Windows pymavlink 2.4.49 left
    # it unbound and its first receive failed (WinError 10022). Run on
    # Linux, this checks the binding; the failure itself is Windows'.
    port = free_port()
    sender = mavutil.mavlink_connection(
        f"udpout:127.0.0.1:{port}", dialect="common", source_system=1
    )
    windows_safe(sender)
    try:
        address = sender.port.getsockname()
        assert address[1] != 0
        assert sender.recv_match(blocking=False) is None  # nothing, no error
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as other:
            other.sendto(heartbeat_bytes(), ("127.0.0.1", address[1]))
        msg = None
        for _ in range(100):
            msg = sender.recv_match(blocking=False)
            if msg is not None:
                break
        assert msg is not None and msg.get_type() == "HEARTBEAT"
        windows_safe(sender)  # a second call changes nothing
        assert sender.port.getsockname() == address
    finally:
        sender.close()


class Resetting:
    """A connection whose receive fails `resets` times as Windows' does after
    an ICMP "port unreachable" (WinError 10054), then gives `message`."""

    def __init__(self, resets: int, message):
        self.resets, self.message, self.calls = resets, message, 0

    def recv_match(self, blocking=False):
        self.calls += 1
        if self.calls <= self.resets:
            raise ConnectionResetError(10054, "connection reset by peer")
        return self.message


def test_a_reset_is_skipped_and_the_message_read():
    message = object()
    connection = Resetting(3, message)
    assert receive(connection) is message
    assert connection.calls == 4
    assert receive(Resetting(0, None)) is None  # nothing waiting


def test_resets_without_end_give_nothing():
    connection = Resetting(10**6, object())
    assert receive(connection, attempts=5) is None
    assert connection.calls == 5


def heartbeat_bytes() -> bytes:
    mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    msg = mav.heartbeat_encode(
        MAV.MAV_TYPE_QUADROTOR, MAV.MAV_AUTOPILOT_PX4, 0, 0, MAV.MAV_STATE_ACTIVE
    )
    return msg.pack(mav)


def test_px4_modes_as_numbers():
    # The custom_mode values QGroundControl and MAVSDK use for PX4.
    assert px4_custom_mode(MAIN_MODE_OFFBOARD) == 393216
    assert px4_custom_mode(MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER) == 50593792
    assert px4_custom_mode(MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND) == 100925440
    assert px4_modes(100925440) == (4, 6)
    assert RATES_AND_THRUST == 128


def odometry(state, time_usec=1_000_000, frame=None, child=None, velocity=None):
    mav = mavutil.mavlink
    return mav.MAVLink_odometry_message(
        time_usec,
        mav.MAV_FRAME_LOCAL_NED if frame is None else frame,
        mav.MAV_FRAME_LOCAL_NED if child is None else child,
        *state[0:3],
        list(state[6:10]),
        *(state[3:6] if velocity is None else velocity),
        *state[10:13],
        [0.0] * 21,
        [0.0] * 21,
        0,
        0,
        0,
    )


def flying_state():
    state = START.copy()
    state[0:3] = [3.0, 2.0, -1.5]
    state[3:6] = [4.0, -1.0, 0.5]
    state[6:10] = quaternion.from_euler(0.3, -0.2, 1.0)
    state[10:13] = [0.5, -0.4, 0.2]
    return state


def test_odometry_in_ned():
    state = flying_state()
    t, back = state_from_odometry(odometry(state, 2_500_000))
    assert t == pytest.approx(2.5)
    np.testing.assert_allclose(back, state, atol=1e-6)  # float32 on the wire


def test_odometry_velocity_in_body_axes_is_turned_to_ned():
    state = flying_state()
    body = quaternion.to_matrix(state[6:10]).T @ state[3:6]
    _, back = state_from_odometry(
        odometry(state, child=MAV.MAV_FRAME_BODY_FRD, velocity=body)
    )
    np.testing.assert_allclose(back[3:6], state[3:6], atol=1e-5)


def test_odometry_that_cannot_be_used():
    state = flying_state()
    with pytest.raises(ValueError, match="not NED"):
        state_from_odometry(odometry(state, frame=MAV.MAV_FRAME_LOCAL_FRD))
    with pytest.raises(ValueError, match="velocity in frame"):
        state_from_odometry(odometry(state, child=MAV.MAV_FRAME_LOCAL_FRD))
    state[3] = np.nan
    with pytest.raises(ValueError, match="does not know"):
        state_from_odometry(odometry(state))


class ScriptedPX4:
    """A PX4 stand-in that follows a script instead of flying: its estimate
    is `script(t)` (t [s] since the first setpoint with thrust after arming;
    START before), whatever it is told. It answers heartbeats, the ODOMETRY
    interval, mode changes and arming, and keeps every message it got. Its
    time moves only when the flight sleeps (`advance`), so a flight runs as
    fast as the computer can."""

    def __init__(self, port: int, script, silent_after=np.inf, leave_at=np.inf):
        self.connection = mavutil.mavlink_connection(
            f"udpout:127.0.0.1:{port}",
            source_system=1,
            source_component=1,
            dialect="common",
        )
        windows_safe(self.connection)
        self.script = script
        self.silent_after = silent_after  # [s] into the flight: no ODOMETRY
        self.leave_at = leave_at  # [s] into the flight: Position mode
        self.time = 0.0
        self.armed_at = None
        self.flying_at = None
        self.mode = (MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER)
        self.interval = None
        self.next_odometry = 0.0
        self.next_beat = 0.0
        self.received = []  # (time, message)

    @property
    def armed(self) -> bool:
        return self.armed_at is not None

    def advance(self, dt: float) -> None:
        self.time += dt
        self.read()
        mav = self.connection.mav
        flown = None if self.flying_at is None else self.time - self.flying_at
        if flown is not None and flown >= self.leave_at:
            self.mode = (3, 0)  # Position mode: the operator took over
        if self.time >= self.next_beat:
            base = MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
            if self.armed:
                base |= MAV.MAV_MODE_FLAG_SAFETY_ARMED
            mav.heartbeat_send(
                MAV.MAV_TYPE_QUADROTOR,
                MAV.MAV_AUTOPILOT_PX4,
                base,
                px4_custom_mode(*self.mode),
                MAV.MAV_STATE_ACTIVE,
            )
            self.next_beat = self.time + 0.5
        silent = flown is not None and flown >= self.silent_after
        if self.interval and self.time >= self.next_odometry and not silent:
            state = START if flown is None else self.script(flown)
            mav.send(odometry(state, round(self.time * 1e6)))
            self.next_odometry += self.interval

    def read(self) -> None:
        while (msg := receive(self.connection)) is not None:
            self.received.append((self.time, msg))
            kind = msg.get_type()
            if kind == "SET_ATTITUDE_TARGET" and self.armed and msg.thrust > 0:
                if self.flying_at is None:
                    self.flying_at = self.time
            if kind != "COMMAND_LONG":
                continue
            if msg.command == MAV.MAV_CMD_SET_MESSAGE_INTERVAL:
                self.interval = msg.param2 * 1e-6
                self.next_odometry = self.time
            elif msg.command == MAV.MAV_CMD_DO_SET_MODE:
                self.mode = (int(msg.param2), int(msg.param3))
            elif msg.command == MAV.MAV_CMD_COMPONENT_ARM_DISARM:
                self.armed_at = self.time if msg.param1 == 1 else None
            accepted = MAV.MAV_RESULT_ACCEPTED
            self.connection.mav.command_ack_send(msg.command, accepted)

    def messages(self, kind: str) -> list:
        return [(t, m) for t, m in self.received if m.get_type() == kind]


def lap_script():
    """Phase 11's lap on the reference engine, 100 samples a second (riendas
    pilot test's flight), as a function of the time since arming."""
    from tests.test_riendas_pilot import reference_flight

    _, states = reference_flight(Pilot(PHASE_11, COURSE))

    def script(t: float) -> np.ndarray:
        return states[min(round(t / 0.01), len(states) - 1)]

    return script


def fly(px4_kwargs, script=None, pilot=None, **flight_kwargs):
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    px4 = ScriptedPX4(port, script or lap_script(), **px4_kwargs)
    pilot = pilot or Pilot(PHASE_11, COURSE)

    def sleep(dt: float) -> None:
        if px4.time > 60.0:  # a flight that never ends is a failure, not a hang
            raise AssertionError("the flight did not end in 60 s")
        px4.advance(dt)

    flight = OffboardFlight(
        link, pilot, clock=lambda: px4.time, sleep=sleep, **flight_kwargs
    )
    try:
        flight.run()
        for _ in range(5):  # let the last command arrive
            px4.advance(0.01)
    finally:
        link.close()
        px4.connection.close()
    return flight, px4


def test_a_whole_lap_through_mavlink():
    flight, px4 = fly({})
    pilot = flight.pilot
    assert pilot.status == "finished"
    assert pilot.lap_time == pytest.approx(3.2346, abs=0.01)
    commands = px4.messages("COMMAND_LONG")
    kinds = [int(m.command) for _, m in commands]
    assert kinds[:3] == [
        MAV.MAV_CMD_SET_MESSAGE_INTERVAL,
        MAV.MAV_CMD_DO_SET_MODE,
        MAV.MAV_CMD_COMPONENT_ARM_DISARM,
    ]
    interval = commands[0][1]
    assert interval.param1 == MAV.MAVLINK_MSG_ID_ODOMETRY
    assert interval.param2 == pytest.approx(1e4)  # 100 Hz
    # A second of setpoints before offboard mode, and offboard before arming.
    setpoints = px4.messages("SET_ATTITUDE_TARGET")
    offboard_at = commands[1][0]
    assert commands[1][1].param2 == MAIN_MODE_OFFBOARD
    assert offboard_at - setpoints[0][0] >= 1.0
    assert commands[2][1].param1 == 1 and commands[2][0] > offboard_at
    # Every command the pilot gave reached PX4, in order, as it gave it.
    for _, m in setpoints:
        assert m.type_mask == RATES_AND_THRUST
        assert (m.target_system, m.target_component) == (1, 1)
    # At least one setpoint for each of the pilot's 50 Hz commands (the last
    # sample ended the lap); which ones they are is the next test's.
    flown = [(t, m) for t, m in setpoints if t > commands[2][0]]
    assert len(flown) >= len(pilot.lap().times) - 1
    # Each carries the time of the sample it answers (PX4's clock, ms): sent
    # 1 ms after that sample, or repeated up to ~21 ms later.
    answered = [(t, m.time_boot_ms / 1000.0) for t, m in flown if m.thrust > 0]
    lags = np.array([t - stamp for t, stamp in answered])
    assert np.all(lags > 0.0) and np.all(lags < 0.0225)
    assert np.min(lags) == pytest.approx(0.001, abs=1e-6)
    # The end: PX4's Hold.
    last = commands[-1][1]
    assert last.command == MAV.MAV_CMD_DO_SET_MODE
    assert (last.param2, last.param3) == (MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER)
    assert "armed in offboard mode: the lap starts" in flight.log


def test_the_commands_are_the_pilots_on_the_wire():
    # The pilot's commands one by one (float32 on the wire).
    seen = []

    class Recording(Pilot):
        def update(self, t, state):
            command = super().update(t, state)
            if command is not None:
                seen.append(command)
            return command

    _, px4 = fly({}, pilot=Recording(PHASE_11, COURSE))
    wire = {
        (round(m.thrust, 5), round(m.body_roll_rate, 5))
        for _, m in px4.messages("SET_ATTITUDE_TARGET")
    }
    for command in seen:
        key = (
            round(float(np.float32(command.thrust)), 5),
            round(float(np.float32(command.rates[0])), 5),
        )
        assert key in wire
    assert len(seen) > 100


def test_a_crash_kills_the_motors():
    def into_the_wall(t):
        state = START.copy()
        state[2] = -1.0
        state[0] = 1.0 - 2.0 * t  # backwards into the wall x = 0
        return state

    flight, px4 = fly({}, script=into_the_wall)
    assert flight.pilot.status == "crashed"
    last = px4.messages("COMMAND_LONG")[-1][1]
    assert last.command == MAV.MAV_CMD_COMPONENT_ARM_DISARM
    assert (last.param1, last.param2) == (0, FORCE_DISARM)


def test_silence_lands():
    flight, px4 = fly({"silent_after": 1.0})
    assert flight.pilot.status == "aborted"
    last = px4.messages("COMMAND_LONG")[-1][1]
    assert (last.param2, last.param3) == (MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND)
    assert px4.mode == (MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND)


def test_when_px4_leaves_offboard_nothing_is_sent():
    flight, px4 = fly({"leave_at": 1.0})
    assert flight.pilot.status == "aborted"
    assert "PX4 left offboard mode" in flight.pilot.reason
    assert px4.mode == (3, 0)  # still the operator's
    assert flight.log[-1] == "nothing sent: PX4 decides"
    kinds = [int(m.command) for _, m in px4.messages("COMMAND_LONG")]
    assert kinds.count(MAV.MAV_CMD_DO_SET_MODE) == 1  # offboard only


def test_no_px4():
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    clock = [0.0]

    def sleep(dt):
        clock[0] += dt

    flight = OffboardFlight(
        link, Pilot(PHASE_11, COURSE), clock=lambda: clock[0], sleep=sleep
    )
    try:
        with pytest.raises(OffboardError, match="no heartbeat from PX4"):
            flight.run()
    finally:
        link.close()
