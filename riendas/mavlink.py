"""MAVLink offboard: the pilot's commands to PX4, PX4's estimate to the pilot.

MAVLink is the language drones and their ground stations speak: small binary
messages (a heartbeat, a position, a command), each with a number and fixed
fields, sent over a serial cable or, here, UDP. pymavlink packs and unpacks
them; MAVLink 2 is the version PX4 speaks.

What a companion computer does to fly PX4 in offboard mode (PX4's offboard
documentation and `MavlinkReceiver::handle_message_set_attitude_target`, main
at commit b5f21ea):
  - it sends a heartbeat about once a second, as every MAVLink system does;
  - it asks for PX4's estimate, ODOMETRY (position and velocity NED,
    attitude BODY -> NED, body rates), at a chosen rate (MAV_CMD_SET_MESSAGE_
    INTERVAL; PX4's onboard link sends it at 30 Hz by default, less than the
    policy's 50);
  - it streams SET_ATTITUDE_TARGET with body rates [rad/s] and the normalised
    thrust (type mask: ignore the attitude); PX4 wants this stream for at
    least a second before it switches to offboard mode or arms in it, and
    leaves offboard mode (its failsafe) if the stream stops;
  - it switches PX4 to offboard mode and arms it (COMMAND_LONG:
    MAV_CMD_DO_SET_MODE with PX4's main mode 6, MAV_CMD_COMPONENT_ARM_DISARM);
  - when the lap ends it does what the pilot says (`riendas.pilot`): hold
    (PX4's Hold, the auto loiter mode), land (PX4's Land) or kill (disarm,
    forced: the motors stop even in the air).

`Link` is the connection: it sends and receives, and keeps what PX4 says of
itself (armed, its mode, its answers to commands). `OffboardFlight` runs a
flight: PX4's samples go to the pilot, the pilot's commands go to PX4. Its
clock and its sleep are given to it, so a test can run a flight against a
stand-in of PX4 without waiting in real time.
"""

import os
import socket
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from jineta.core import quaternion
from riendas.frame import StartFrame
from riendas.pilot import HOLD, KILL, LAND, Pilot

# pymavlink chooses MAVLink 1 or 2 when it is imported, from this variable.
os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil

MAV = mavutil.mavlink

# PX4's modes (src/modules/commander/px4_custom_mode.h): a heartbeat's
# custom_mode carries the main mode in bits 16-23 and the sub mode in 24-31.
MAIN_MODE_AUTO = 4
MAIN_MODE_OFFBOARD = 6
SUB_MODE_AUTO_LOITER = 3  # PX4's Hold
SUB_MODE_AUTO_LAND = 6

# MAV_CMD_COMPONENT_ARM_DISARM's second parameter that disarms even in flight.
FORCE_DISARM = 21196

# SET_ATTITUDE_TARGET's type mask for body rates and thrust: ignore the attitude.
RATES_AND_THRUST = MAV.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE

# The PX4 SITL link meant for a companion computer: PX4 sends to UDP 14540.
SITL_CONNECTION = "udpin:0.0.0.0:14540"


def windows_safe(connection: Any) -> None:
    """Let a pymavlink UDP connection receive before it has sent, on Windows
    as on Linux.

    Windows refuses to receive on a UDP socket that has not been bound yet
    (WinError 10022: pymavlink 2.4.49 binds only a listening connection, so a
    sending one that reads before it has sent fails; later pymavlink binds
    both). A socket that is not bound is bound to a free port; on Linux that
    changes nothing else. (Windows' other habit, WinError 10054, is
    `receive`'s.)"""
    sock = getattr(connection, "port", None)
    if not isinstance(sock, socket.socket):
        return
    try:
        bound = sock.getsockname()[1] != 0
    except OSError:  # Windows: a socket that is not bound has no name
        bound = False
    if not bound:
        sock.bind(("0.0.0.0", 0))


def receive(connection: Any, attempts: int = 100) -> Any:
    """The next message waiting on a pymavlink connection, or None.

    Windows answers a UDP send to a port nobody listens on (yet) with an ICMP
    "port unreachable", and reports it as an error on the socket's next
    receive (WinError 10054, ConnectionResetError), even on a socket that
    sends to many places; a stand-in started before the flight that listens
    to it meets it at once. It says nothing about the messages waiting, so
    it is skipped (`attempts` times at most, then None)."""
    for _ in range(attempts):
        try:
            return connection.recv_match(blocking=False)
        except ConnectionResetError:
            continue
    return None


def px4_custom_mode(main: int, sub: int = 0) -> int:
    """A heartbeat's custom_mode for PX4's main and sub mode."""
    return (main << 16) | (sub << 24)


def px4_modes(custom_mode: int) -> tuple[int, int]:
    """PX4's (main, sub) mode from a heartbeat's custom_mode."""
    return (custom_mode >> 16) & 0xFF, (custom_mode >> 24) & 0xFF


def encode_parameter(value: float, integer: bool) -> tuple[float, int]:
    """A parameter's value and type as PX4 sends and takes them in PARAM_SET
    and PARAM_VALUE: a float as it is; an integer with its four bytes read as
    a float (PX4 encodes parameters bytewise)."""
    if integer:
        packed = struct.pack("<i", int(value))
        return struct.unpack("<f", packed)[0], MAV.MAV_PARAM_TYPE_INT32
    return float(value), MAV.MAV_PARAM_TYPE_REAL32


def decode_parameter(value: float, kind: int) -> float:
    """The value of a PARAM_VALUE (see `encode_parameter`)."""
    if kind == MAV.MAV_PARAM_TYPE_INT32:
        return float(struct.unpack("<i", struct.pack("<f", value))[0])
    return float(value)


def state_from_odometry(msg: Any) -> tuple[float, np.ndarray]:
    """The time [s] and state (13: the rigid body's layout, NED) of an
    ODOMETRY message from PX4. The position must be in the local NED frame
    (PX4 says LOCAL_FRD when it has no heading: the course needs north); the
    velocity in local NED or in body FRD axes (then turned to NED). Raises
    ValueError otherwise, or when a number is not finite (PX4 sends NaN for
    what it does not know)."""
    if msg.frame_id != MAV.MAV_FRAME_LOCAL_NED:
        raise ValueError(f"ODOMETRY position in frame {msg.frame_id}, not NED")
    q = np.array(msg.q, dtype=float)
    velocity = np.array([msg.vx, msg.vy, msg.vz], dtype=float)
    if msg.child_frame_id == MAV.MAV_FRAME_BODY_FRD:
        velocity = quaternion.to_matrix(q / np.linalg.norm(q)) @ velocity
    elif msg.child_frame_id != MAV.MAV_FRAME_LOCAL_NED:
        raise ValueError(f"ODOMETRY velocity in frame {msg.child_frame_id}")
    state = np.concatenate(
        [
            [msg.x, msg.y, msg.z],
            velocity,
            q,
            [msg.rollspeed, msg.pitchspeed, msg.yawspeed],
        ]
    ).astype(float)
    if not np.all(np.isfinite(state)) or np.linalg.norm(q) < 0.5:
        raise ValueError("ODOMETRY with numbers PX4 does not know")
    state[6:10] /= np.linalg.norm(state[6:10])
    return msg.time_usec * 1e-6, state


@dataclass
class Link:
    """A MAVLink connection to PX4 (pymavlink's address: "udpin:0.0.0.0:14540"
    listens where PX4 SITL sends to a companion computer). We are a companion
    computer: system 255 is free in a SITL set-up, 191 is MAVLink's
    MAV_COMP_ID_ONBOARD_COMPUTER.

    After `poll`: `target` (PX4's system and component, from its heartbeat),
    `armed`, `mode` (main, sub), `acks` (command -> its last result),
    `texts` (PX4's status texts) and the ODOMETRY samples received."""

    address: str = SITL_CONNECTION
    source_system: int = 255
    source_component: int = MAV.MAV_COMP_ID_ONBOARD_COMPUTER
    target: tuple[int, int] | None = field(default=None, init=False)
    armed: bool = field(default=False, init=False)
    mode: tuple[int, int] = field(default=(0, 0), init=False)
    acks: dict[int, int] = field(default_factory=dict, init=False)
    texts: list[str] = field(default_factory=list, init=False)
    parameters: dict[str, float] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.connection = mavutil.mavlink_connection(
            self.address,
            source_system=self.source_system,
            source_component=self.source_component,
            dialect="common",
        )
        windows_safe(self.connection)
        self.mav = self.connection.mav
        self.started = time.monotonic()

    def close(self) -> None:
        self.connection.close()

    def poll(self) -> list[tuple[float, np.ndarray]]:
        """Read every message waiting; returns the ODOMETRY samples among them
        (time [s], state), and keeps what PX4 says of itself."""
        samples = []
        while True:
            msg = receive(self.connection)
            if msg is None:
                return samples
            kind = msg.get_type()
            if kind == "HEARTBEAT" and msg.autopilot == MAV.MAV_AUTOPILOT_PX4:
                self.target = (msg.get_srcSystem(), msg.get_srcComponent())
                self.armed = bool(msg.base_mode & MAV.MAV_MODE_FLAG_SAFETY_ARMED)
                self.mode = px4_modes(msg.custom_mode)
            elif kind == "ODOMETRY":
                try:
                    samples.append(state_from_odometry(msg))
                except ValueError as error:
                    self.texts.append(f"ODOMETRY refused: {error}")
            elif kind == "COMMAND_ACK":
                self.acks[msg.command] = msg.result
            elif kind == "STATUSTEXT":
                self.texts.append(msg.text)
            elif kind == "PARAM_VALUE":
                name = msg.param_id.rstrip("\x00")
                self.parameters[name] = decode_parameter(
                    msg.param_value, msg.param_type
                )

    def _target(self) -> tuple[int, int]:
        if self.target is None:
            raise RuntimeError("no heartbeat from PX4 yet")
        return self.target

    def heartbeat(self) -> None:
        self.mav.heartbeat_send(
            MAV.MAV_TYPE_ONBOARD_CONTROLLER, MAV.MAV_AUTOPILOT_INVALID, 0, 0, 0
        )

    def command(self, command: int, *params: float) -> None:
        """A COMMAND_LONG to PX4 (up to seven parameters, the rest 0); its
        answer arrives later in `acks`."""
        values = [*params, *[0.0] * (7 - len(params))]
        self.acks.pop(command, None)
        self.mav.command_long_send(*self._target(), command, 0, *values)

    def set_parameter(self, name: str, value: float, integer: bool) -> None:
        """Ask PX4 to set a parameter; it answers with PARAM_VALUE (in
        `parameters` after `poll`)."""
        encoded, kind = encode_parameter(value, integer)
        self.parameters.pop(name, None)
        self.mav.param_set_send(*self._target(), name.encode("ascii"), encoded, kind)

    def request_odometry(self, rate: float) -> None:
        """Ask PX4 for its ODOMETRY `rate` times a second."""
        self.command(
            MAV.MAV_CMD_SET_MESSAGE_INTERVAL,
            MAV.MAVLINK_MSG_ID_ODOMETRY,
            1e6 / rate,
        )

    def set_mode(self, main: int, sub: int = 0) -> None:
        self.command(
            MAV.MAV_CMD_DO_SET_MODE,
            MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            main,
            sub,
        )

    def arm(self) -> None:
        self.command(MAV.MAV_CMD_COMPONENT_ARM_DISARM, 1)

    def disarm(self, force: bool = False) -> None:
        self.command(MAV.MAV_CMD_COMPONENT_ARM_DISARM, 0, FORCE_DISARM if force else 0)

    def setpoint(
        self, thrust: float, rates: np.ndarray, stamp: float | None = None
    ) -> None:
        """Body rates [rad/s] FRD and the normalised thrust, the attitude
        ignored. `stamp`: the time [s] of PX4's sample the command answers,
        sent as its time_boot_ms (PX4 does not use it; a stand-in measures
        the latency with it); without it, the time since the link opened."""
        if stamp is None:
            stamp = time.monotonic() - self.started
        milliseconds = round(1000.0 * stamp) % 2**32
        self.mav.set_attitude_target_send(
            milliseconds,
            *self._target(),
            RATES_AND_THRUST,
            [1.0, 0.0, 0.0, 0.0],
            float(rates[0]),
            float(rates[1]),
            float(rates[2]),
            float(thrust),
        )


def set_parameters(
    link: Link,
    values: dict[str, float],
    integers: frozenset[str] = frozenset(),
    timeout: float = 10.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> set[str]:
    """Set PX4's parameters and wait for each to be confirmed (its PARAM_VALUE
    with the value asked, to float32); unconfirmed ones are asked again every
    half second. Returns the names not confirmed after `timeout` [s]."""
    start = clock()
    while link.target is None:
        link.poll()
        if clock() - start > timeout:
            return set(values)
        sleep(0.05)
    waiting = dict(values)
    last_sent = -np.inf
    while waiting and clock() - start <= timeout:
        if clock() - last_sent >= 0.5:
            for name, value in waiting.items():
                link.set_parameter(name, value, name in integers)
            last_sent = clock()
        sleep(0.02)
        link.poll()
        for name in list(waiting):
            got = link.parameters.get(name)
            if got is not None and np.isclose(
                got, np.float32(waiting[name]), rtol=1e-6, atol=1e-9
            ):
                del waiting[name]
    return set(waiting)


class OffboardError(RuntimeError):
    """PX4 did not answer, or refused, before the flight could start."""


@dataclass
class OffboardFlight:
    """One lap flown by `pilot` through PX4 in offboard mode over `link`.

    rate: setpoints a second at least (a new command is sent at once; the
        last one is repeated between them).
    warmup: [s] of setpoints (thrust 0, no rates) before offboard mode and
        arming: PX4 wants the stream first.
    odometry_rate: ODOMETRY asked of PX4 a second (above the policy's 50 Hz).
    timeout: [s] to wait for each of PX4's answers before giving up.
    spoolup: [s] after arming before the lap starts (thrust 0 meanwhile):
        PX4 ramps its motors up for COM_SPOOLUP_TIME (1 s by default) after
        arming and limits them until then.
    align: put PX4's frame on the course's at the first sample of the lap
        (`riendas.frame`): for SITL, whose frame starts where PX4 booted; not
        for a lab whose frame is the course's.
    clock, sleep: the time [s] and the wait; real time by default.
    """

    link: Link
    pilot: Pilot
    rate: float = 50.0
    warmup: float = 1.0
    odometry_rate: float = 100.0
    timeout: float = 5.0
    spoolup: float = 1.5
    align: bool = False
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    log: list[str] = field(default_factory=list)
    latest: tuple[float, float] | None = field(default=None, init=False)
    neutral: bool = field(default=False, init=False)
    frame: StartFrame | None = field(default=None, init=False)

    def say(self, text: str) -> None:
        self.log.append(text)

    def run(self) -> Pilot:
        """Fly the lap: connect, stream, offboard, arm, fly, end as the pilot
        says. Returns the pilot (its status, its lap). Raises OffboardError if
        PX4 does not get ready."""
        link, pilot = self.link, self.pilot
        self._wait(lambda: link.target is not None, "heartbeat from PX4")
        link.request_odometry(self.odometry_rate)
        self._wait(lambda: self.latest is not None, "ODOMETRY from PX4")
        self.say("streaming setpoints")
        self.neutral = True
        start = self.clock()
        self._wait(lambda: self.clock() - start >= self.warmup, "", forever=True)
        link.set_mode(MAIN_MODE_OFFBOARD)
        self._wait(lambda: link.mode[0] == MAIN_MODE_OFFBOARD, "offboard mode")
        link.arm()
        armed = self.clock()
        self._wait(lambda: link.armed, "arming")
        self._wait(lambda: self.clock() - armed >= self.spoolup, "", forever=True)
        self.say("armed in offboard mode: the lap starts")
        self._fly()
        self.say(f"lap ended: {pilot.status} ({pilot.reason}); {pilot.ending}")
        self.end(pilot.ending)
        return pilot

    def _fly(self) -> None:
        """The lap: every sample to the pilot, its commands to PX4."""
        link, pilot = self.link, self.pilot
        last_sent = last_beat = self.clock()
        while not pilot.done:
            fresh = False
            for t, state in self._poll():
                if self.align:
                    if self.frame is None:
                        self.frame = StartFrame(state, pilot.start)
                    state = self.frame(state)
                fresh = pilot.update(t, state) is not None or fresh
                if pilot.done:
                    return
            now = self.clock()
            if self.latest is not None:
                sample_time, received = self.latest
                pilot.expired(sample_time + now - received)
            if not pilot.done and not (
                link.armed and link.mode[0] == MAIN_MODE_OFFBOARD
            ):
                pilot.abort("PX4 left offboard mode", ending="")
            if pilot.done:
                return
            command = pilot.command
            if fresh or now - last_sent >= 1.0 / self.rate:
                if command is None:
                    link.setpoint(0.0, np.zeros(3))
                else:
                    stamp = pilot.t0 + command.time  # the sample it answers
                    link.setpoint(command.thrust, command.rates, stamp)
                last_sent = now
            if now - last_beat >= 1.0:
                link.heartbeat()
                last_beat = now
            self.sleep(0.001)

    def _poll(self) -> list[tuple[float, np.ndarray]]:
        samples = self.link.poll()
        if samples:
            self.latest = (samples[-1][0], self.clock())
        return samples

    def _wait(self, ready: Callable[[], bool], what: str, forever=False) -> None:
        """Poll, with heartbeats and (once streaming) neutral setpoints, until
        `ready`; OffboardError after `timeout` (never, `forever`)."""
        start = self.clock()
        last_beat = -np.inf
        while True:
            self._poll()
            if ready():
                return
            now = self.clock()
            if not forever and now - start > self.timeout:
                raise OffboardError(f"no {what} after {self.timeout:.0f} s")
            if now - last_beat >= 1.0:
                self.link.heartbeat()
                last_beat = now
            if self.neutral:
                self.link.setpoint(0.0, np.zeros(3))
            self.sleep(1.0 / self.rate)

    def end(self, ending: str) -> None:
        """What the pilot said at the end; nothing if PX4 has left offboard
        mode by itself (its failsafe, or the operator: theirs to decide)."""
        link = self.link
        if ending == KILL:
            link.disarm(force=True)
        elif ending == LAND:
            link.set_mode(MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND)
        elif ending == HOLD:
            link.set_mode(MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER)
        else:
            self.say("nothing sent: PX4 decides")
            return
        self.say(f"sent: {ending}")
