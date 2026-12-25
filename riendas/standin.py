"""A stand-in for PX4 made of Jineta: the whole loop over the network without PX4.

PX4 software-in-the-loop needs Linux (WSL2 on Windows). Before that, and to
test `riendas` anywhere, `StandIn` plays PX4's part on the other end of the
MAVLink link: it speaks as PX4 does on the link meant for a companion computer
(heartbeats with PX4's modes, ODOMETRY at the rate asked, answers to commands)
and flies Jineta's reference engine (the Iris on its landing gear, optionally
with its motor lag and the ground effect) at 100 Hz:

  - disarmed: the motors stop; it stands on the floor;
  - armed in offboard mode: each SET_ATTITUDE_TARGET's normalised thrust
    (turned into newtons by `jinete.px4`, as PX4's allocation means it)
    and body rates go to Jineta's rate loop (`RatePilot`), as in training;
  - Hold (PX4's auto loiter): Jineta's velocity autopilot holds still;
  - Land: the velocity autopilot comes down at 0.7 m/s and disarms once its
    land detector says it has landed;
  - it takes parameters (PARAM_SET, answered with PARAM_VALUE) and keeps them,
    but for names it is told it does not have (`unknown`), as PX4 does;
  - it can report its state in another frame (`origin`, `heading`), as PX4
    SITL does from where it booted;
  - offboard mode needs the setpoints: it is refused unless one arrived in
    the last 0.5 s, and left for Land when none has for `offboard_loss` (1 s;
    PX4's COM_OF_LOSS_T; what PX4 then does depends on its COM_OBL_RC_ACT).

It is not PX4: its rate loop is Jineta's unless it is given PX4's
(`px4`, phase 14b: `jinete.px4`, PX4's loop as PX4 runs it), its estimate is
the true state (rounded to float32 by MAVLink) unless it is given sensors
(`sensors`: the onboard estimate of `atalaya.estimator` is what it reports,
and PX4's loop reads a gyro with their noise), and it checks nothing before
arming. A `latency` [s] is the time from a sample to the moment the rate
loop gets the command that answers it, as the environment's latency is
(phase 15, loose end 64): each setpoint carries the time of its sample, so it
is held until that time plus the latency, and the network's own share is
taken off command by command (a command that arrives later than that is
flown at once and counted in `late`). With all of them (`--lab --px4-loop`)
a policy flies in the world it was trained in, behind a real network. What
it checks
is everything on our side of the link: the messages, the order of the
start, the timing, and the latency from a sample to the command that
answers it (each command carries its sample's time, `Link.setpoint`), which
it keeps in `latencies`.

It can play a weaker or a stronger drone than the profile's (`hover_thrust`,
phase 20): the same drone with the mass that gives it that hover thrust. What is
sent to it stays normalised by the profile, as PX4 keeps its parameters whatever
the drone carries; `riendas.hover` has to find out.

Its time moves with `advance(dt)`: a test passes it as the flight's sleep and
both run as fast as the computer can, step by step (`lockstep`, deterministic);
`run()` follows the wall clock, for a flight from another program
(`python -m riendas.standin`, then `python -m riendas` in another window).
"""

import argparse
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from jineta.atalaya.estimator import MOCAP_LAB, BatchEstimator, Sensors
from jineta.campo.course import Course, load_course
from jineta.core import quaternion
from jineta.core.environment import GRAVITY
from jineta.core.integrators import rk4_step
from jineta.core.rigid_body import normalize_attitude
from jineta.doma.policy import Agent
from jineta.jinete.contact import GroundContact, resting_height
from jineta.jinete.control import Autopilot, RatePilot
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.profiles import MULTIROTOR_PROFILES, MultirotorProfile
from jineta.jinete.proximity import GroundEffect
from jineta.jinete.px4 import PX4RateParams, PX4RatePilot, thrust_newtons
from jineta.picadero.drone import IRIS_DRONE, load_drone
from jineta.picadero.world import World
from riendas.mavlink import (
    MAIN_MODE_AUTO,
    MAIN_MODE_OFFBOARD,
    MAV,
    SUB_MODE_AUTO_LAND,
    SUB_MODE_AUTO_LOITER,
    decode_parameter,
    mavutil,
    px4_custom_mode,
    receive,
    windows_safe,
)

LAND_SPEED = 0.7  # [m/s] down, while landing (chosen)
STREAM_NEEDED = 0.5  # [s]: offboard mode is refused without a setpoint since


@dataclass
class StandIn:
    """PX4's part, played by Jineta (see the module). `address` is where it
    sends (pymavlink's form; PX4 SITL sends to UDP 14540)."""

    course: Course
    address: str = "udpout:127.0.0.1:14540"
    profile: MultirotorProfile = MULTIROTOR_PROFILES["iris"]
    motor_lag: bool = False
    ground_effect: bool = False
    dt: float = 0.01
    offboard_loss: float = 1.0
    heartbeat_period: float = 1.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    heading: float = 0.0
    unknown: frozenset[str] = frozenset()
    px4: PX4RateParams | None = None
    sensors: Sensors | None = None
    latency: float = 0.0
    seed: int = 0
    hover_thrust: float | None = None
    time: float = field(default=0.0, init=False)
    armed: bool = field(default=False, init=False)
    mode: tuple[int, int] = field(
        default=(MAIN_MODE_AUTO, SUB_MODE_AUTO_LOITER), init=False
    )
    latencies: list[float] = field(default_factory=list, init=False)
    late: int = field(default=0, init=False)
    parameters: dict[str, float] = field(default_factory=dict, init=False)
    stop: bool = field(default=False, init=False)
    events: list[str] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        params, gains, gear, _ = self.profile
        self.connection = mavutil.mavlink_connection(
            self.address, source_system=1, source_component=1, dialect="common"
        )
        windows_safe(self.connection)
        if self.hover_thrust is not None:
            if not 0.0 < self.hover_thrust < 1.0:
                raise ValueError("hover_thrust must be between 0 and 1")
            carried = float(thrust_newtons(self.hover_thrust, params)) / GRAVITY
            params = replace(params, mass=carried)
        self.vehicle = Multirotor(
            params,
            contact=GroundContact(gear),
            motor_lag=self.motor_lag,
            ground_effect=GroundEffect() if self.ground_effect else None,
        )
        if not self.latency >= 0.0:
            raise ValueError("latency must be >= 0")
        self.rng = np.random.default_rng(self.seed)
        self.rate_pilot: RatePilot | PX4RatePilot
        if self.px4 is None:
            self.rate_pilot = RatePilot(self.vehicle, gains.rate, self.dt, landed=True)
        else:
            noise = 0.0 if self.sensors is None else self.sensors.gyro_noise_density
            self.rate_pilot = PX4RatePilot(
                self.vehicle,
                self.px4,
                self.dt,
                landed=True,
                gyro_noise=noise / np.sqrt(self.dt),
                rng=self.rng,
            )
        self.autopilot = Autopilot(self.vehicle, gains, self.dt, landed=True)
        self.state = self.vehicle.initial_state(
            self.course.start_state(resting_height(gear, params.mass))
        )
        self.estimator: BatchEstimator | None = None
        if self.sensors is not None:
            self.estimator = BatchEstimator(self.sensors, 1, self.dt)
            self.estimator.reset(None, self.state[None, :13], self.rng)
        # Setpoints on their way to the rate loop with a latency: (time due,
        # thrust, rates); a physics step starting at or after the time due
        # flies it.
        self.pending: list[tuple[float, float, np.ndarray]] = []
        self.physics_time = 0.0
        self.thrust = 0.0
        self.rates = np.zeros(3)
        self.last_setpoint = -np.inf
        self.interval: float | None = None
        self.next_odometry = 0.0
        self.next_beat = 0.0

    def close(self) -> None:
        self.connection.close()

    def advance(self, dt: float) -> None:
        """Let `dt` [s] pass: read what arrived, fly the physics steps that
        fit, send the samples and heartbeats that are due."""
        self.time += dt
        self.read()
        self._failsafe()
        while self.physics_time + self.dt <= self.time + 1e-12:
            self._step()
            self.physics_time += self.dt
            if self.interval is not None and self.physics_time >= (
                self.next_odometry - 1e-9
            ):
                self._send_odometry()
                self.next_odometry += self.interval
        if self.time >= self.next_beat:
            self._heartbeat()
            self.next_beat = self.time + self.heartbeat_period

    def run(self, seconds: float = np.inf, period: float = 0.0005) -> None:
        """Follow the wall clock for `seconds` (Ctrl+C, or `stop` set from
        another thread, ends it sooner)."""
        start = time.monotonic() - self.time
        try:
            while self.time < seconds and not self.stop:
                self.advance(time.monotonic() - start - self.time)
                time.sleep(period)
        except KeyboardInterrupt:
            pass

    # ---- the link -----------------------------------------------------------

    def read(self) -> None:
        while (msg := receive(self.connection)) is not None:
            kind = msg.get_type()
            if kind == "SET_ATTITUDE_TARGET":
                self._setpoint(msg)
            elif kind == "COMMAND_LONG":
                result = self._command(msg)
                self.connection.mav.command_ack_send(msg.command, result)
            elif kind == "PARAM_SET":
                name = msg.param_id.rstrip("\x00")
                if name in self.unknown:
                    continue  # PX4 does not answer a name it does not have
                self.parameters[name] = decode_parameter(
                    msg.param_value, msg.param_type
                )
                self.connection.mav.param_value_send(
                    name.encode("ascii"), msg.param_value, msg.param_type, 0, 0
                )

    def _setpoint(self, msg) -> None:
        if not msg.type_mask & MAV.ATTITUDE_TARGET_TYPEMASK_ATTITUDE_IGNORE:
            return  # only body rates and thrust are flown here
        self.last_setpoint = self.time
        rates = np.array([msg.body_roll_rate, msg.body_pitch_rate, msg.body_yaw_rate])
        thrust = float(np.clip(msg.thrust, 0.0, 1.0))
        stamp = msg.time_boot_ms / 1000.0
        # A stamp on this clock answers one of its samples (the neutral
        # setpoints before a lap may carry another program's clock: they are
        # zero, and neither measured nor counted).
        answers = 0.0 <= self.time - stamp < 1.0
        flying = self.mode[0] == MAIN_MODE_OFFBOARD and self.armed and msg.thrust > 0
        if self.latency > 0.0:
            # The rate loop gets it `latency` after its sample (after its
            # arrival when it answers none); later than that: at once.
            due = (stamp if answers else self.time) + self.latency
            if due < self.time and flying:
                self.late += 1
            self.pending.append((due, thrust, rates))
            self.pending.sort(key=lambda item: item[0])  # stable: equal dues in order
        else:
            self.thrust, self.rates = thrust, rates
        if flying and answers and self.time > stamp:
            self.latencies.append(self.time - stamp)

    def _command(self, msg) -> int:
        accepted, denied = MAV.MAV_RESULT_ACCEPTED, MAV.MAV_RESULT_DENIED
        if msg.command == MAV.MAV_CMD_SET_MESSAGE_INTERVAL:
            if msg.param1 == MAV.MAVLINK_MSG_ID_ODOMETRY and msg.param2 > 0:
                self.interval = max(msg.param2 * 1e-6, self.dt)
                self.next_odometry = self.physics_time + self.dt
                return accepted
            return denied
        if msg.command == MAV.MAV_CMD_DO_SET_MODE:
            mode = (int(msg.param2), int(msg.param3))
            if mode[0] == MAIN_MODE_OFFBOARD:
                if self.time - self.last_setpoint > STREAM_NEEDED:
                    self.events.append(f"{self.time:.3f} offboard refused")
                    return denied
                mode = (MAIN_MODE_OFFBOARD, 0)
            self._set_mode(mode)
            return accepted
        if msg.command == MAV.MAV_CMD_COMPONENT_ARM_DISARM:
            if msg.param1 == 1:
                self.armed = True
                self.rate_pilot.landed = self.autopilot.landed = True
                self.events.append(f"{self.time:.3f} armed")
            else:
                self._disarm("forced" if msg.param2 == 21196 else "disarmed")
            return accepted
        return MAV.MAV_RESULT_UNSUPPORTED

    def _set_mode(self, mode: tuple[int, int]) -> None:
        if mode != self.mode:
            self.mode = mode
            self.events.append(f"{self.time:.3f} mode {mode}")
            if mode[0] == MAIN_MODE_AUTO:
                landed = self.rate_pilot.landed
                self.autopilot.reset()
                self.autopilot.landed = landed
                self.autopilot.yaw_command = quaternion.to_euler(self.state[6:10])[2]

    def _disarm(self, how: str) -> None:
        self.armed = False
        self.events.append(f"{self.time:.3f} {how}")

    def _failsafe(self) -> None:
        if (
            self.armed
            and self.mode[0] == MAIN_MODE_OFFBOARD
            and self.time - self.last_setpoint > self.offboard_loss
        ):
            self.events.append(f"{self.time:.3f} offboard lost")
            self._set_mode((MAIN_MODE_AUTO, SUB_MODE_AUTO_LAND))

    def _heartbeat(self) -> None:
        base = MAV.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
        if self.armed:
            base |= MAV.MAV_MODE_FLAG_SAFETY_ARMED
        self.connection.mav.heartbeat_send(
            MAV.MAV_TYPE_QUADROTOR,
            MAV.MAV_AUTOPILOT_PX4,
            base,
            px4_custom_mode(*self.mode),
            MAV.MAV_STATE_ACTIVE,
        )

    def reported(self) -> np.ndarray:
        """The state as PX4 would report it (the true state, or the estimate
        with sensors): in a frame whose origin is the
        course's point `origin` and whose x axis has the course heading
        `heading` (PX4 SITL's frame starts where it booted, x north)."""
        if self.estimator is None:
            y = self.state[:13].copy()
        else:
            y = self.estimator.estimate[0].copy()
        turn = quaternion.from_euler(0.0, 0.0, -self.heading)
        r = quaternion.to_matrix(turn)
        y[0:3] = r @ (y[0:3] - np.asarray(self.origin))
        y[3:6] = r @ y[3:6]
        y[6:10] = quaternion.multiply(turn, y[6:10])
        return y

    def _send_odometry(self) -> None:
        y = self.reported()
        self.connection.mav.odometry_send(
            round(self.physics_time * 1e6),
            MAV.MAV_FRAME_LOCAL_NED,
            MAV.MAV_FRAME_LOCAL_NED,
            *y[0:3],
            list(y[6:10]),
            *y[3:6],
            *y[10:13],
            [float("nan")] * 21,
            [float("nan")] * 21,
            0,
            MAV.MAV_ESTIMATOR_TYPE_AUTOPILOT,
            100,
        )

    # ---- the physics --------------------------------------------------------

    def _step(self) -> None:
        """One physics step from `physics_time`, with what PX4 would command."""
        t, y = self.physics_time, self.state
        while self.pending and self.pending[0][0] <= t + 1e-9:
            _, self.thrust, self.rates = self.pending.pop(0)
        if not self.armed:
            self.vehicle.rotor_speed_command = np.zeros(len(self.vehicle.params.rotors))
        elif self.mode[0] == MAIN_MODE_OFFBOARD:
            self.rate_pilot.thrust_command = float(
                thrust_newtons(self.thrust, self.profile.params)
            )
            self.rate_pilot.rate_command = self.rates
            self.rate_pilot(t, y)
        else:
            down = LAND_SPEED if self.mode[1] == SUB_MODE_AUTO_LAND else 0.0
            self.autopilot.velocity_command = np.array([0.0, 0.0, down])
            self.autopilot(t, y)
            if self.mode[1] == SUB_MODE_AUTO_LAND and self.autopilot.landed:
                self._disarm("landed")
        self.state = normalize_attitude(
            rk4_step(self.vehicle.derivative, t, y, self.dt)
        )
        if self.estimator is not None:
            self.estimator.step(y[None, :13], self.state[None, :13], self.rng)


def summary(stand_in: StandIn) -> str:
    """The latencies measured, in a line."""
    lat = np.array(stand_in.latencies) * 1000.0
    if len(lat) == 0:
        return "no commands answered a sample"
    line = (
        f"{len(lat)} commands; latency from sample to command: median "
        f"{np.median(lat):.1f} ms, 95 % {np.percentile(lat, 95):.1f} ms, "
        f"max {np.max(lat):.1f} ms"
    )
    if stand_in.latency > 0.0:
        line += (
            f"; {stand_in.late} arrived after their {1000 * stand_in.latency:.0f} ms"
        )
    return line


def stand_in_for(world: World, address: str, **kwargs) -> StandIn:
    """The stand-in playing a world (phase 15): its course, its drone (its
    profile's numbers: nothing drawn), the effects of its realism (the motor
    lag, the ground effect, the sensors, PX4's rate loop as the drone's) and
    its latency in all."""
    realism = world.realism
    return StandIn(
        world.course,
        address,
        profile=world.drone.profile,
        motor_lag=realism.motor_lag,
        ground_effect=realism.ground_effect,
        px4=realism.autopilot,
        sensors=realism.sensors,
        latency=realism.latency,
        **kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Jineta playing PX4 on the companion computer's MAVLink link"
    )
    parser.add_argument("--course", help="a course file (default: the first course)")
    parser.add_argument(
        "--agent",
        help="play the world this agent was trained in (its course, drone, lab)",
    )
    parser.add_argument("--drone", help="a drone file (default: the Iris)")
    parser.add_argument("--address", default="udpout:127.0.0.1:14540")
    parser.add_argument("--motor-lag", action="store_true")
    parser.add_argument("--ground-effect", action="store_true")
    parser.add_argument(
        "--px4-loop", action="store_true", help="PX4's rate loop instead of Jineta's"
    )
    parser.add_argument(
        "--sensors", action="store_true", help="report the onboard estimate"
    )
    parser.add_argument(
        "--latency",
        type=float,
        default=0.0,
        help="[s] from a sample to the rate loop, the network's share included",
    )
    parser.add_argument(
        "--lab",
        action="store_true",
        help="the lab of phase 12: motor lag, ground effect, sensors, 20 ms in all",
    )
    parser.add_argument(
        "--hover-thrust",
        type=float,
        help="play a drone that hovers at this share of its thrust (its mass changed)",
    )
    parser.add_argument("--seconds", type=float, default=np.inf)
    args = parser.parse_args()
    lab = args.lab
    if args.agent:
        effects = (args.lab, args.motor_lag, args.ground_effect, args.px4_loop)
        if any(effects) or args.sensors or args.latency > 0.0:
            parser.error("--agent plays the agent's lab: give no effects with it")
        from riendas.__main__ import agent_world

        world = agent_world(Agent.load(args.agent), args.course)
        if args.drone:
            world = replace(world, drone=load_drone(args.drone))
        stand_in = stand_in_for(
            world.nominal(), args.address, hover_thrust=args.hover_thrust
        )
    else:
        drone = load_drone(args.drone) if args.drone else IRIS_DRONE
        stand_in = StandIn(
            load_course(Path(args.course or "courses/first_course.yaml")),
            args.address,
            profile=drone.profile,
            motor_lag=args.motor_lag or lab,
            ground_effect=args.ground_effect or lab,
            px4=drone.px4 if args.px4_loop else None,
            sensors=MOCAP_LAB if args.sensors or lab else None,
            latency=args.latency if args.latency > 0.0 or not lab else 0.02,
            hover_thrust=args.hover_thrust,
        )
    effects = [
        name
        for name, on in (
            ("motor lag", stand_in.motor_lag),
            ("ground effect", stand_in.ground_effect),
            ("sensors", stand_in.sensors is not None),
            (f"latency {1000 * stand_in.latency:.0f} ms", stand_in.latency > 0.0),
            ("PX4's rate loop", stand_in.px4 is not None),
        )
        if on
    ]
    print(f"Jineta as PX4, sending to {args.address}; Ctrl+C to stop")
    print(f"  {stand_in.course.name}")
    print(f"  {', '.join(effects) if effects else 'no lab effects'}")
    if args.hover_thrust is not None:
        mass = stand_in.vehicle.params.mass
        print(f"  a drone of {mass:.3f} kg: it hovers at {args.hover_thrust:.3f}")
    try:
        stand_in.run(args.seconds)
    finally:
        stand_in.close()
    for event in stand_in.events:
        print(" ", event)
    print(summary(stand_in))


if __name__ == "__main__":
    main()
