"""Motors, propellers and batteries (guarnes.powertrain, phase 22): on a made-up
bench test written from known coefficients the fits give them back; on the real
ones the model goes through the full-throttle row and stays near the others; the
battery's sag is the one of a circuit solved by hand; the lag is what the motor's
equation does, integrated."""

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.guarnes import powertrain as pt
from jineta.guarnes.battery import Battery
from jineta.guarnes.catalog import catalog
from jineta.guarnes.powertrain import GRAM, RPM, Pair, Row

K_T, MOMENT, K, R, I0 = 1.2e-5, 0.014, 0.0104, 0.25, 0.8
PAIRS = {key: power.pair for key, power in catalog().pairs.items()}


def made_up(torque=True) -> Pair:
    """A bench test of a motor and a propeller that follow the model exactly."""
    rows = []
    for throttle in (0.4, 0.6, 0.8, 1.0):
        # K w + R (k_Q w^2 / K + I0) = s V
        a, b, c = R * K_T * MOMENT / K, K, R * I0 - throttle * 16.0
        w = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
        amps = K_T * MOMENT * w * w / K + I0
        rows.append(
            Row(throttle, 16.0, amps if throttle == 1.0 else amps * throttle,
                w / RPM, K_T * w * w / GRAM, K_T * MOMENT * w * w if torque else None)
        )  # fmt: skip
    return Pair(
        1.0 / (K * RPM), 0.1, I0, 17.0, (3, 4), 0.064, (0.028, 0.030), 0.254, 0.013,
        tuple(rows),
    )  # fmt: skip


# ---- the fits ----------------------------------------------------------------------


@pytest.mark.parametrize("torque", [True, False])
def test_the_fits_give_back_what_the_bench_was_made_of(torque):
    pair = made_up(torque)
    assert pair.motor_constant == pytest.approx(K)
    assert pair.thrust_coefficient == pytest.approx(K_T)
    assert pair.moment_constant == pytest.approx(MOMENT)
    assert pair.resistance == pytest.approx(R)
    assert pair.working_resistance == pytest.approx(R)
    for row in pair.bench:
        assert pair.speed(16.0, row.throttle) == pytest.approx(row.rpm * RPM)
    c_t, c_q = pair.coefficients()
    turns = pair.full.rpm / 60.0
    assert c_t * 1.225 * turns**2 * 0.254**4 == pytest.approx(pair.full.grams * GRAM)
    assert c_q * 1.225 * turns**2 * 0.254**5 == pytest.approx(
        MOMENT * pair.full.grams * GRAM
    )


@pytest.mark.parametrize("key", PAIRS)
def test_the_model_goes_through_the_full_throttle_row(key):
    pair, row = PAIRS[key], PAIRS[key].full
    speed = pair.speed(row.volts)
    assert speed == pytest.approx(row.rpm * RPM, rel=1e-9)
    assert pair.current(speed) == pytest.approx(row.amps, rel=1e-9)
    assert pair.thrust_coefficient * speed**2 == pytest.approx(
        row.grams * GRAM, rel=0.10
    )


@pytest.mark.parametrize("key", PAIRS)
def test_the_rows_at_part_throttle_check_it(key):
    """They were not used for the resistance: from half throttle up the speed is
    within 17 % and the thrust the fit gives, within 9 %."""
    pair = PAIRS[key]
    for row in pair.bench:
        if row.throttle < 0.5:
            continue
        ratio = pair.speed(row.volts, row.throttle) / (row.rpm * RPM)
        assert 0.83 < ratio < 1.03, row
        thrust = pair.thrust_coefficient * (row.rpm * RPM) ** 2
        assert thrust == pytest.approx(row.grams * GRAM, rel=0.09), row


@pytest.mark.parametrize("key", PAIRS)
def test_the_propellers_are_propellers(key):
    """No bench can beat an ideal disc: the share of the shaft's power that ends up
    in the air it must move (figure of merit) is under 1, and well over 0."""
    c_t, c_q = PAIRS[key].coefficients()
    merit = c_t**1.5 / (np.sqrt(np.pi / 2) * 2.0 * np.pi * c_q)
    assert 0.3 < merit < 0.85


def test_the_winding_alone_would_be_too_strong():
    """Why the resistance is fitted: the datasheet's is less than half of it. (Where
    there is a datasheet's: of the F60 PRO V nobody publishes it.)"""
    published = [p for p in catalog().pairs.values() if "winding" not in p.estimated]
    assert len(published) == len(PAIRS) - 1
    for pair in (power.pair for power in published):
        assert 2.0 < pair.resistance / pair.winding < 3.2


def test_a_bench_that_contradicts_the_motor_is_refused():
    pair = made_up()
    fields = {k: getattr(pair, k) for k in pair.__dataclass_fields__}
    with pytest.raises(ValueError, match="full throttle"):
        Pair(**{**fields, "bench": pair.bench[:-1]})
    with pytest.raises(ValueError, match="KV"):
        Pair(**{**fields, "kv": pair.kv * 0.7})


# ---- on a battery ------------------------------------------------------------------


def test_the_sag_is_the_circuits():
    """Four motors at full throttle: the pack's volts, less 4 I R_pack, are what
    each one would need on a stiff supply for that speed."""
    pair, battery = made_up(), Battery(4, 5.2, 35.0)
    speed = pt.full_speed(pair, battery)
    amps = pt.full_current(pair, battery)
    assert amps == pytest.approx(4 * pair.current(speed))
    volts = battery.voltage() - amps * battery.resistance
    assert pair.speed(volts) == pytest.approx(speed)
    lost = 1.0 - (speed / pair.speed(battery.voltage())) ** 2
    assert pt.sag(pair, battery) == pytest.approx(lost)
    assert 0.0 < lost < 0.2


def test_a_battery_that_empties_slows_the_rotors():
    pair, battery = made_up(), Battery(4, 5.2, 35.0)
    left = pt.charge_left_at(pair, battery, 0.9)
    assert 0.0 < left < 0.5
    assert pt.full_speed(pair, battery, used=1.0 - left) == pytest.approx(
        0.9 * pt.full_speed(pair, battery), rel=1e-6
    )


def test_hovering():
    pair, mass = made_up(), 1.75
    speed = pt.hover_speed(pair, mass)
    assert 4 * K_T * speed**2 == pytest.approx(mass * GRAVITY)
    # At exactly a row's thrust, that row's watts.
    row = pair.bench[1]
    power = pt.hover_power(pair, 4 * row.grams * 1e-3)
    assert power == pytest.approx(4 * row.volts * row.amps)
    # The time is the charge over the current that gives that power.
    battery = Battery(4, 5.2, 35.0)
    minutes = pt.hover_minutes(pair, battery, mass)
    amps = 60.0 * 0.8 * 5.2 / minutes
    volts = battery.energy(0.8) / (0.8 * 5.2) - amps * battery.resistance
    assert volts * amps == pytest.approx(pt.hover_power(pair, mass))


def test_nobody_measured_a_hover_below_the_bench():
    pair = made_up()
    light = 4 * 0.9 * pair.bench[0].grams * 1e-3
    assert np.isnan(pt.hover_power(pair, light))
    assert np.isnan(pt.hover_minutes(pair, Battery(4, 5.2, 35.0), light))


def test_the_x500_hovers_as_long_as_its_maker_says():
    """Holybro: about 18 minutes with a 4S 5000 mAh and nothing on it. Frame,
    motors, propellers, ESCs, wiring, autopilot and battery: 1.578 kg."""
    minutes = pt.hover_minutes(
        PAIRS["air2216_kv920_t1045"], Battery(4, 5.0, 35.0), 1.578
    )
    assert 16.0 < minutes < 21.0


# ---- the lag -----------------------------------------------------------------------


def test_the_lag_is_the_motors_equation():
    """J dw/dt = K (s V - K w) / R - K I0 - k_Q w^2, integrated from 1 % below the
    speed it settles at: after one time constant, 1 - 1/e of the way."""
    pair = made_up()
    w0 = pt.hover_speed(pair, 1.75)
    tau = pair.lag(w0)
    k_q = pair.shaft_coefficient
    drive = K * w0 / R * K + k_q * w0**2  # what holds w0
    w, steps = 0.99 * w0, 20000
    for _ in range(steps):
        w += tau / steps * (drive - K * K * w / R - k_q * w * w) / pair.inertia
    assert (w - 0.99 * w0) / (0.01 * w0) == pytest.approx(1 - np.exp(-1), abs=2e-3)


def test_what_turns():
    pair = made_up()
    blades = 0.25 * 0.013 * 0.127**2
    bell = 0.5 * 0.064 * (0.85 * 0.014) ** 2
    assert pair.inertia == pytest.approx(blades + bell)


def test_large_propellers_are_slower():
    small, large = PAIRS["v2207_kv1750_t5147"], PAIRS["mn4006_kv380_p15x5"]
    assert small.lag(pt.hover_speed(small, 0.6)) < 0.03
    assert 0.06 < large.lag(pt.hover_speed(large, 3.2)) < 0.15


def test_the_rotor_drag_is_between_the_two_drones_known():
    """Over D^3, the geometric mean of the Iris's and the X500's: as many times
    more than one as less than the other."""
    iris, x500 = 1.75e-4, 8.06428e-5
    more = pt.ROTOR_DRAG * pt.DENSITY * 0.27923**3 / x500
    less = iris / (pt.ROTOR_DRAG * pt.DENSITY * 0.256**3)
    assert more == pytest.approx(less)
    assert 1.0 < more < 2.0
