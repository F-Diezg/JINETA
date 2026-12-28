"""PX4's gains for a drone nobody has tuned (guarnes.tuning, phase 22): the
authority is what the simulator's rotors do; the margins are the ones PX4's own
loop shows when it is run, step by step, with its gains turned up until it breaks;
and `design` stops at the margins asked for, on the drones known and on others."""

from dataclasses import replace

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.guarnes.build import assemble, recipe_from_dict
from jineta.guarnes.catalog import catalog
from jineta.guarnes.tuning import (
    GAIN_MARGIN,
    PHASE_MARGIN,
    _gains,
    _margins,
    authority,
    design,
    margins,
    max_tilt,
    thrust_floor,
)
from jineta.jinete.profiles import IRIS
from jineta.jinete.px4 import PX4RateController, PX4RateParams, hover_thrust

BUILDS = {name: assemble(recipe_from_dict(b)) for name, b in catalog().builds.items()}
EVERY = {"Iris": IRIS, **{name: made.params for name, made in BUILDS.items()}}


def _lag(params):
    return (params.motor_time_constant_up + params.motor_time_constant_down) / 2


def swing(params, px4: PX4RateParams, axis: int, seconds: float = 6.0) -> float:
    """PX4's own controller turning this drone about one axis, from a small rate:
    how large the last second's motion is next to the first's."""
    dt, tau = 0.01, _lag(params)
    loop = PX4RateController(params, px4, dt)
    turning = authority(params)
    hover = hover_thrust(params)
    keep = np.exp(-dt / tau)
    rate, torque, seen = np.zeros(3), np.zeros(3), []
    rate[axis] = 1e-3
    arms = np.array([r.position for r in params.rotors])
    spins = np.array([r.spin for r in params.rotors])
    for _ in range(round(seconds / dt)):
        out = loop.update(np.zeros(3), hover, rate) * params.max_rotor_thrust
        wanted = np.array(
            [-arms[:, 1] @ out, arms[:, 0] @ out, params.moment_constant * spins @ out]
        ) / np.diag(params.inertia)  # fmt: skip
        wanted[[i for i in range(3) if i != axis]] = 0.0
        # The motors' lag, exact over a step with the command held.
        rate = rate + wanted * dt + (torque - wanted) * tau * (1.0 - keep)
        torque = wanted + (torque - wanted) * keep
        seen.append(rate[axis])
    assert np.all(turning > 0.0)
    seen = np.abs(seen)
    return float(max(seen[-100:]) / max(seen[:100]))


# ---- the loop ----------------------------------------------------------------------


def test_the_authority_is_worked_by_hand_on_the_x500s_layout():
    """Four rotors at +-a, each giving 1/sqrt(2) of its thrust for a roll torque
    of 1 (what PX4's mix scales a square X to)."""
    params = EVERY["10 inch"]
    a = abs(params.rotors[0].position[1])
    thrust = params.max_rotor_thrust
    expected = 4 * a * thrust * 2**-0.5 / params.inertia[0, 0]
    assert authority(params)[0] == pytest.approx(expected, rel=0.02)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name", EVERY)
def test_the_gain_margin_is_where_px4s_loop_breaks(name, axis):
    params = EVERY[name]
    px4 = design(params)
    margin = margins(params, px4, axis).gain
    assert swing(params, px4.scaled(0.92 * margin), axis) < 0.5
    assert swing(params, px4.scaled(1.08 * margin), axis) > 2.0


def test_more_delay_eats_the_phase_margin():
    """The same gains on motors twice as slow."""
    params = EVERY["10 inch"]
    px4 = design(params)
    m = margins(params, px4)
    slower = margins(
        replace(params, motor_time_constant_up=0.2, motor_time_constant_down=0.2), px4
    )
    assert 0.0 < slower.phase < m.phase


def test_without_gain_the_loop_never_crosses():
    weak = PX4RateParams(p=(1e-7,) * 3, i=(0.0,) * 3, d=(0.0,) * 3)
    m = margins(IRIS, weak)
    assert (m.crossover, m.phase, m.gain) == (0.0, 180.0, np.inf)


def test_an_unstable_loop_does_not_pass_for_a_good_one():
    """The phase past a whole turn must not read as a comfortable margin."""
    for name, params in EVERY.items():
        wild = design(params).scaled(20.0)
        m = margins(params, wild)
        assert m.gain < GAIN_MARGIN or m.phase < PHASE_MARGIN, name


def test_a_loop_that_is_mostly_integral_oscillates():
    """Its phase starts beyond -180 degrees: the margin is negative, not a whole
    turn of it (np.angle's)."""
    params = EVERY["10 inch"]
    heavy = PX4RateParams(p=(0.02,) * 3, i=(4.0,) * 3, d=(0.0,) * 3)
    assert margins(params, heavy).phase < 0.0
    assert swing(params, heavy, 0) > 2.0


# ---- the design --------------------------------------------------------------------


@pytest.mark.parametrize("name", EVERY)
def test_the_design_keeps_its_margins_and_no_more(name):
    params = EVERY[name]
    px4 = design(params)
    k, tau = authority(params), _lag(params)
    for axis in range(3):
        m = margins(params, px4, axis)
        # Three figures of a gain: a hair under is the rounding's.
        assert m.gain > 0.97 * GAIN_MARGIN and m.phase > PHASE_MARGIN - 1.0
        at_top = px4.p[axis] >= (0.199 if axis == 2 else 0.499)
        if not at_top:
            p, i, d = _gains(1.12 * px4.p[axis], axis, k[axis], tau)
            more = replace(px4, p=(p,) * 3, i=(i,) * 3, d=(d,) * 3)
            m = _margins(more, axis, k[axis], tau, 0.01)
            assert m.gain < GAIN_MARGIN or m.phase < PHASE_MARGIN


def test_the_gains_are_ones_px4_takes():
    for made in BUILDS.values():
        px4 = made.rate_loop
        assert PX4RateParams.from_px4(px4.to_px4()) == px4
        assert all(0.01 <= p <= 0.5 for p in px4.p)
        assert all(0.0 <= d <= 0.01 for d in px4.d)
        assert px4.kd[2] == 0.0 and px4.p[2] <= 0.2


def test_d_stops_at_px4s_limit():
    assert _gains(0.5, 0, 10.0, 0.1)[2] == 0.01
    assert _gains(0.1, 0, 10.0, 0.1)[2] == pytest.approx(0.006)


def test_slow_motors_make_a_slow_loop():
    params = EVERY["10 inch"]
    fast = replace(params, motor_time_constant_up=0.02, motor_time_constant_down=0.02)
    assert (
        margins(fast, design(fast)).crossover
        > 1.3 * margins(params, design(params)).crossover
    )


def test_large_propellers_get_px4s_slower_filters():
    cutoffs = {
        name: (made.rate_loop.gyro_cutoff, made.rate_loop.dgyro_cutoff)
        for name, made in BUILDS.items()
    }
    assert cutoffs == {
        "5 inch": (90.0, 50.0),
        "7 inch": (40.0, 20.0),
        "10 inch": (30.0, 20.0),
        "14 inch": (30.0, 20.0),
        "15 inch": (30.0, 20.0),
    }


# ---- the loops above ---------------------------------------------------------------


def test_a_slower_drone_leans_less():
    assert max_tilt(5.0) == 25.0 and max_tilt(100.0) == 37.0
    assert max_tilt(27.4) == 30.0


def test_a_strong_drone_can_still_come_down():
    assert thrust_floor(2.0) == 0.1
    for ratio in (3.0, 6.0, 10.0):
        floor = thrust_floor(ratio)
        assert floor * ratio * GRAVITY <= 0.31 * GRAVITY
