"""From a motor, its propeller and a battery to a rotor of the simulator.

What the simulator needs of a rotor is T = k_T w^2 [N], the reaction torque per
thrust [m], its largest speed [rad/s] and how fast it follows its command [s].

Propeller. T = C_T rho n^2 D^4 and Q = C_Q rho n^2 D^5, with n in turns a second:
C_T and C_Q say how good the shape is, whatever its size. Here they are fitted to
the maker's bench test of that propeller on that motor (thrust against speed).

Motor. `jinete.propulsion`'s model: the voltage left after the back-EMF K w drives
the current through the resistance, and the current above the no-load one makes the
torque. The winding resistance of a datasheet is not enough: with it, seven bench
tests of five motors come out 14 to 29 % too fast at full throttle, 29 to 65 % too
strong (the ESC, the heat and the losses of the iron are missing). So the
resistance is the one that reproduces the bench's full-throttle row
(`Pair.resistance`, 2.3 to 3 times the winding's); the rows at part throttle check
it.

Battery. At full throttle n motors share one pack: each sees V - n I R_pack, which
is the same as a motor of resistance R + n R_pack on a battery that does not sag.
The largest speed is therefore that of a full battery, sagging under full
throttle. While a drone flies in the simulator it stays there (agreed in phase
22): a lap uses about 1 % of the charge, and the ranges of the training cover a
battery that runs down (`charge_left_at`).

Lag. Near a speed w a rotor follows its command as a first-order lag,

    J dw' = -(K^2 / R + 2 k_Q w) w'   ->   tau = J / (K^2 / R + 2 k_Q w),

J the inertia of the propeller and of the motor's bell, R here the one that fits
all the bench's rows. J is estimated from masses and sizes, so tau is an estimate
too: compare it with a real motor's before trusting it. It is given for the speed of
the hover.
"""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from jineta.core.environment import GRAVITY
from jineta.guarnes.battery import Battery
from jineta.guarnes.solids import BLADE_INERTIA
from jineta.jinete.propulsion import PropulsionParams, rotor_speed

DENSITY = 1.225  # [kg/m^3], the bench's air and the simulator's reference
RPM = np.pi / 30.0  # [rad/s]
GRAM = 1e-3 * GRAVITY  # [N], as a bench reads a thrust

# The rotor drag's coefficient over rho D^3: the geometric mean of the two drones
# known, both from PX4's Gazebo models (Iris 1.75e-4 with D 0.256 m, X500 8.06428e-5
# with D 0.27923 m). They are 2.8 times apart; the ranges draw half to double.
ROTOR_DRAG = float(
    np.sqrt(1.75e-4 / 0.256**3 * 8.06428e-5 / 0.27923**3) / DENSITY
)  # fmt: skip

# The bell and magnets of an outrunner turn: taken as half its mass, at 85 % of its
# outer radius. Estimated.
BELL_MASS, BELL_RADIUS = 0.5, 0.85

KEPT_CHARGE = 0.2  # of the battery, when a flight's time is reckoned


@dataclass(frozen=True)
class Row:
    """A line of a bench test: throttle 0..1, [V], [A], [rpm], thrust [g] and, if
    given, torque [N m]."""

    throttle: float
    volts: float
    amps: float
    rpm: float
    grams: float
    torque: float | None = None


@dataclass(frozen=True)
class Pair:
    """A motor and a propeller tested together by the maker.

    kv [rpm/V], winding [ohm], no_load [A], max_current [A], cells: (fewest, most)
    it is made for; motor_mass, propeller_mass [kg]; motor_size: (diameter,
    height) [m]; diameter: the propeller's [m].
    """

    kv: float
    winding: float
    no_load: float
    max_current: float
    cells: tuple[int, int]
    motor_mass: float
    motor_size: tuple[float, float]
    diameter: float
    propeller_mass: float
    bench: tuple[Row, ...]

    def __post_init__(self) -> None:
        if not self.bench or self.full.throttle != 1.0:
            raise ValueError("the bench test needs a row at full throttle, the last")
        if not self.resistance > self.winding:
            raise ValueError("the bench's full throttle does not fit the motor's KV")

    @property
    def full(self) -> Row:
        return self.bench[-1]

    @property
    def motor_constant(self) -> float:
        """K [V s/rad] = [N m/A]."""
        return 1.0 / (self.kv * RPM)

    @cached_property
    def resistance(self) -> float:
        """The one that gives the bench's full-throttle speed [ohm]."""
        row = self.full
        return (row.volts - self.motor_constant * row.rpm * RPM) / row.amps

    @cached_property
    def working_resistance(self) -> float:
        """One resistance for all the bench's rows, least squares [ohm]: how the
        motor answers in flight, below full throttle. At part throttle s the motor
        gets s V, and its current is the battery's over s."""
        amps = np.array([row.amps / row.throttle for row in self.bench])
        lost = np.array(
            [
                row.throttle * row.volts - self.motor_constant * row.rpm * RPM
                for row in self.bench
            ]
        )
        return max(float(lost @ amps / (amps @ amps)), self.winding)

    @cached_property
    def thrust_coefficient(self) -> float:
        """k_T [N/(rad/s)^2], least squares over the bench's rows."""
        square = np.array([row.rpm * RPM for row in self.bench]) ** 2
        thrust = np.array([row.grams for row in self.bench]) * GRAM
        return float(thrust @ square / (square @ square))

    @property
    def shaft_coefficient(self) -> float:
        """k_Q [N m/(rad/s)^2] that the motor's current pays for, at full throttle:
        with it the model goes through that row."""
        row = self.full
        torque = self.motor_constant * (row.amps - self.no_load)
        return torque / (row.rpm * RPM) ** 2

    @cached_property
    def moment_constant(self) -> float:
        """Torque per thrust [m]: the bench's when it measured a torque, else what
        the current says (some 10 % less where both are known)."""
        rows = [row for row in self.bench if row.torque is not None]
        if not rows:
            return self.shaft_coefficient / self.thrust_coefficient
        square = np.array([row.rpm * RPM for row in rows]) ** 2
        torque = np.array([row.torque for row in rows])
        return float(torque @ square / (square @ square) / self.thrust_coefficient)

    def coefficients(self) -> tuple[float, float]:
        """(C_T, C_Q) of the propeller at rest."""
        n2 = (2.0 * np.pi) ** 2
        c_thrust = self.thrust_coefficient * n2 / (DENSITY * self.diameter**4)
        return c_thrust, c_thrust * self.moment_constant / self.diameter

    def speed(self, volts: float, throttle: float = 1.0, extra: float = 0.0) -> float:
        """Rotor speed [rad/s] on a supply of `volts`, with `extra` [ohm] more in
        series, at rest in still air."""
        n2 = (2.0 * np.pi) ** 2
        params = PropulsionParams(
            diameter=self.diameter,
            motor_constant=self.motor_constant,
            resistance=self.resistance + extra,
            no_load_current=self.no_load,
            max_voltage=volts,
            c_thrust=(self.coefficients()[0], 0.0, 0.0),
            c_torque=(
                self.shaft_coefficient * n2 / (DENSITY * self.diameter**5),
                0.0,
                0.0,
            ),
        )
        return rotor_speed(params, 0.0, throttle, DENSITY)

    def current(self, speed: float) -> float:
        """Of the motor at a speed [A]."""
        return self.shaft_coefficient * speed**2 / self.motor_constant + self.no_load

    @property
    def inertia(self) -> float:
        """What turns, about its shaft [kg m^2] (estimated)."""
        blades = BLADE_INERTIA * self.propeller_mass * (self.diameter / 2.0) ** 2
        bell = BELL_RADIUS * self.motor_size[0] / 2.0
        return blades + BELL_MASS * self.motor_mass * bell**2

    def lag(self, speed: float) -> float:
        """Time constant near a speed [s] (estimated)."""
        electric = self.motor_constant**2 / self.working_resistance
        return self.inertia / (electric + 2.0 * self.shaft_coefficient * speed)


def full_speed(pair: Pair, battery: Battery, rotors: int = 4, used: float = 0.0):
    """The largest speed [rad/s]: every rotor at full throttle, the battery
    sagging, with a share `used` of its charge gone."""
    return pair.speed(battery.voltage(used), 1.0, rotors * battery.resistance)


def full_current(pair: Pair, battery: Battery, rotors: int = 4) -> float:
    """Of the battery with every rotor at full throttle, full [A]."""
    return rotors * pair.current(full_speed(pair, battery, rotors))


def sag(pair: Pair, battery: Battery, rotors: int = 4) -> float:
    """The share of the largest thrust that the battery's sag takes."""
    return (
        1.0 - (full_speed(pair, battery, rotors) / pair.speed(battery.voltage())) ** 2
    )


def charge_left_at(pair: Pair, battery: Battery, share: float, rotors: int = 4):
    """The charge left (0..1) when the largest speed has fallen to `share` of the
    full battery's."""
    least = share * full_speed(pair, battery, rotors)
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2.0
        if full_speed(pair, battery, rotors, middle) > least:
            low = middle
        else:
            high = middle
    return 1.0 - low


def hover_speed(pair: Pair, mass: float, rotors: int = 4) -> float:
    """[rad/s]"""
    return float(np.sqrt(mass * GRAVITY / rotors / pair.thrust_coefficient))


def hover_power(pair: Pair, mass: float, rotors: int = 4) -> float:
    """What the rotors take to hold a mass up [W]: the bench's own watts at that
    speed, between its rows. nan below the slowest: nobody measured it, and the
    losses there are most of it."""
    speeds = np.array([row.rpm * RPM for row in pair.bench])
    watts = np.array([row.volts * row.amps for row in pair.bench])
    speed = hover_speed(pair, mass, rotors)
    if speed < 0.97 * speeds[0]:
        return float("nan")
    return float(rotors * np.interp(speed, speeds, watts))


def hover_minutes(pair: Pair, battery: Battery, mass: float, rotors: int = 4) -> float:
    """How long it hovers, down to `KEPT_CHARGE`; only the rotors count.
    nan when the bench did not go so low (`hover_power`)."""
    used = 1.0 - KEPT_CHARGE
    volts = battery.energy(used) / (used * battery.capacity)
    power = hover_power(pair, mass, rotors)
    # P = (V - I R) I: the smaller of the two currents.
    r = battery.resistance
    root = volts**2 - 4.0 * r * power
    if root <= 0.0:
        return 0.0
    amps = (volts - np.sqrt(root)) / (2.0 * r)
    return float(60.0 * used * battery.capacity / amps)
