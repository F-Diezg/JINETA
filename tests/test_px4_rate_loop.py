"""PX4's rate loop (jinete.px4): its filters against closed forms, its PID by
hand, its allocation against PX4's own unit tests, every stage against PX4's
flight log in SITL (tests/data/px4_sitl_rate_loop.npz, written by
riendas.px4log), and the closed loop on the Iris against PX4 in SITL."""

from pathlib import Path

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.core.simulation import run
from jineta.jinete.control import RatePilot
from jineta.jinete.multirotor import Multirotor, MultirotorParams, Rotor
from jineta.jinete.profiles import IRIS, IRIS_RATE_GAINS
from jineta.jinete.px4 import (
    INTEGRAL_ERROR_SCALE,
    MINIMUM_YAW_MARGIN,
    THRUST_Z,
    Allocation,
    PX4RateController,
    PX4RateParams,
    PX4RatePilot,
    _desaturation_gain,
    allocate,
    alpha,
    butterworth,
    dgyro_alpha,
    effectiveness,
    normalized_mix,
    saturation_flags,
    thrust_scale,
)

FIXTURE = Path(__file__).resolve().parent / "data" / "px4_sitl_rate_loop.npz"


def response(b: np.ndarray, frequency: float, sample_rate: float) -> float:
    """|H| of a second-order filter [b0, b1, b2, a1, a2] at a frequency."""
    z = np.exp(-1j * 2.0 * np.pi * frequency / sample_rate)
    b0, b1, b2, a1, a2 = b
    return abs((b0 + b1 * z + b2 * z * z) / (1.0 + a1 * z + a2 * z * z))


# --- filters -----------------------------------------------------------------


@pytest.mark.parametrize("sample_rate, cutoff", [(250.0, 40.0), (100.0, 40.0)])
def test_butterworth_passes_dc_halves_power_at_cutoff_and_stops_nyquist(
    sample_rate, cutoff
):
    b = butterworth(sample_rate, cutoff)
    assert response(b, 0.0, sample_rate) == pytest.approx(1.0, abs=1e-12)
    # The bilinear transform is prewarped at the cutoff: exactly -3 dB there.
    assert response(b, cutoff, sample_rate) == pytest.approx(np.sqrt(0.5), abs=1e-12)
    assert response(b, sample_rate / 2.0, sample_rate) == pytest.approx(0.0, abs=1e-12)
    # Butterworth: no peak in the pass band.
    frequencies = np.linspace(0.0, cutoff, 50)
    gains = [response(b, f, sample_rate) for f in frequencies]
    assert np.all(np.diff(gains) <= 1e-12)


@pytest.mark.parametrize("cutoff", [0.0, 50.0, 60.0, -1.0])
def test_butterworth_is_off_outside_zero_to_half_the_sample_rate(cutoff):
    np.testing.assert_array_equal(butterworth(100.0, cutoff), [1, 0, 0, 0, 0])


def test_first_order_filter_weight_and_its_step_response():
    dt, cutoff = 0.004, 2.0
    tau = 1.0 / (2.0 * np.pi * cutoff)
    a = alpha(dt, cutoff)
    assert a == pytest.approx(dt / (tau + dt))
    assert alpha(dt, 0.0) == 1.0
    y, n = 0.0, round(tau / dt)
    for _ in range(n):
        y += a * (1.0 - y)
    assert y == pytest.approx(1.0 - (1.0 - a) ** n)
    assert y == pytest.approx(1.0 - np.exp(-1.0), abs=0.02)  # one time constant
    # The D term's filter is off where PX4 refuses its cutoff.
    assert dgyro_alpha(250.0, 20.0) == pytest.approx(alpha(0.004, 20.0))
    assert dgyro_alpha(30.0, 20.0) == 1.0


def test_filters_follow_a_constant_rate_and_differentiate_a_ramp():
    loop = PX4RateController(IRIS, PX4RateParams(), 0.004)
    for _ in range(200):
        rate, acceleration = loop.filter([0.3, -0.2, 0.1])
    np.testing.assert_allclose(rate, [0.3, -0.2, 0.1], atol=1e-12)
    np.testing.assert_allclose(acceleration, 0.0, atol=1e-9)
    slope = np.array([5.0, -2.0, 1.0])  # rad/s^2
    for k in range(400):
        rate, acceleration = loop.filter(slope * 0.004 * (k + 1))
    np.testing.assert_allclose(acceleration, slope, rtol=1e-9)


def test_reset_settles_the_gyro_filter_on_a_rate():
    loop = PX4RateController(IRIS, PX4RateParams(), 0.004)
    loop.reset([1.0, 2.0, -0.5])
    rate, acceleration = loop.filter([1.0, 2.0, -0.5])
    np.testing.assert_allclose(rate, [1.0, 2.0, -0.5], rtol=1e-12)
    np.testing.assert_allclose(acceleration, 0.0, atol=1e-9)


# --- the PID ------------------------------------------------------------------

NO_FILTERS = {"gyro_cutoff": 0.0, "dgyro_cutoff": 0.0, "yaw_torque_cutoff": 0.0}


def test_proportional_term_is_p_times_k_times_the_error():
    px4 = PX4RateParams(i=(0, 0, 0), d=(0, 0, 0), k=(2.0, 1.0, 0.5), **NO_FILTERS)
    loop = PX4RateController(IRIS, px4, 0.004)
    rate, _ = loop.filter([0.1, 0.2, 0.3])
    torque = loop.torque([0.5, -0.5, 1.0], rate, landed=False)
    np.testing.assert_allclose(
        torque, [2.0 * 0.15 * 0.4, 0.15 * -0.7, 0.5 * 0.2 * 0.7], rtol=1e-12
    )


def test_integral_grows_by_i_e_dt_less_for_large_errors_and_is_clamped():
    dt = 0.004
    px4 = PX4RateParams(d=(0, 0, 0), **NO_FILTERS)
    loop = PX4RateController(IRIS, px4, dt)
    rate, _ = loop.filter([0.0, 0.0, 0.0])
    error = np.array([1.0, -3.0, 6.0])
    first = loop.torque(error, rate, landed=False)
    np.testing.assert_allclose(first, px4.kp * error, rtol=1e-12)  # integral after
    factor = 1.0 - (error / INTEGRAL_ERROR_SCALE) ** 2
    np.testing.assert_allclose(loop.integral, px4.ki * error * dt * factor, rtol=1e-12)
    for _ in range(5000):
        loop.torque(error, rate, landed=False)
    np.testing.assert_allclose(np.abs(loop.integral), px4.limit)


def test_a_cycle_that_saturates_flags_the_next_cycles_integral():
    """The axes one allocation could not give are flagged for the next
    cycle's integral (PX4's control_allocator_status)."""
    px4 = PX4RateParams(p=(0.5, 0.5, 0.2), **NO_FILTERS)
    loop = PX4RateController(IRIS, px4, 0.004)
    loop.update([0.1, 0.0, 0.0], 0.5, [0.0, 0.0, 0.0])
    assert not loop.saturated_up.any() and not loop.saturated_down.any()
    loop.update([4.0, 0.0, 0.0], 0.5, [0.0, 0.0, 0.0])  # 2: beyond the motors
    assert loop.saturated_up[0] and not loop.saturated_down[0]
    held = loop.integral[0]
    assert held > 0.0  # it grew in the cycle that saturated
    loop.update([4.0, 0.0, 0.0], 0.5, [0.0, 0.0, 0.0])
    assert loop.integral[0] == held


def test_no_integral_while_landed():
    loop = PX4RateController(IRIS, PX4RateParams(**NO_FILTERS), 0.004)
    rate, _ = loop.filter([0.0, 0.0, 0.0])
    for _ in range(10):
        loop.torque([1.0, 1.0, 1.0], rate, landed=True)
    np.testing.assert_array_equal(loop.integral, 0.0)


def test_a_saturated_axis_stops_integrating_towards_its_saturation():
    loop = PX4RateController(IRIS, PX4RateParams(**NO_FILTERS), 0.004)
    rate, _ = loop.filter([0.0, 0.0, 0.0])
    loop.saturated_up = np.array([True, False, False])
    loop.saturated_down = np.array([False, True, False])
    loop.torque([1.0, -1.0, 1.0], rate, landed=False)
    assert loop.integral[0] == 0.0 and loop.integral[1] == 0.0
    assert loop.integral[2] > 0.0
    loop.torque([-1.0, 1.0, 0.0], rate, landed=False)  # away from it: integrates
    assert loop.integral[0] < 0.0 and loop.integral[1] > 0.0


def test_derivative_term_opposes_the_angular_acceleration():
    px4 = PX4RateParams(p=(0, 0, 0), i=(0, 0, 0), gyro_cutoff=0.0, dgyro_cutoff=0.0)
    loop = PX4RateController(IRIS, px4, 0.004)
    slope = np.array([10.0, -4.0, 0.0])
    for k in range(5):
        rate, _ = loop.filter(slope * 0.004 * (k + 1))
    torque = loop.torque([0.0, 0.0, 0.0], rate, landed=False)
    np.testing.assert_allclose(torque[:2], -px4.kd[:2] * slope[:2], rtol=1e-9)


def test_yaw_torque_follows_its_first_order_filter():
    dt = 0.004
    px4 = PX4RateParams(i=(0, 0, 0), d=(0, 0, 0), gyro_cutoff=0.0, dgyro_cutoff=0.0)
    loop = PX4RateController(IRIS, px4, dt)
    rate, _ = loop.filter([0.0, 0.0, 0.0])
    a = alpha(dt, px4.yaw_torque_cutoff)
    for n in range(1, 60):
        torque = loop.torque([0.0, 0.0, 1.0], rate, landed=False)
        assert torque[2] == pytest.approx(px4.kp[2] * (1.0 - (1.0 - a) ** n))


def test_parameters_are_checked_and_scaled():
    with pytest.raises(ValueError):
        PX4RateParams(p=(0.1, 0.1))
    with pytest.raises(ValueError):
        PX4RateParams(i=(-0.1, 0.1, 0.1))
    with pytest.raises(ValueError):
        PX4RateParams(thrust_model_factor=1.5)
    with pytest.raises(ValueError):
        PX4RateController(IRIS, PX4RateParams(), 0.0)
    assert PX4RateParams() == PX4RateParams(p=[0.15, 0.15, 0.2])
    assert hash(PX4RateParams()) == hash(PX4RateParams())
    faster = PX4RateParams().scaled(2.0)
    np.testing.assert_allclose(faster.kp, 2.0 * PX4RateParams().kp)
    np.testing.assert_allclose(faster.ki, 2.0 * PX4RateParams().ki)
    np.testing.assert_allclose(faster.kd, 2.0 * PX4RateParams().kd)


# --- the allocation -----------------------------------------------------------


def unit_mix() -> np.ndarray:
    """The mix of PX4's desaturation unit tests: their quadrotor's
    pseudo-inverse, roll, pitch and yaw not normalised (the test leaves
    `_normalize_rpy` false)."""
    return normalized_mix(effectiveness(unit_quad_x()), normalize_rpy=False)


def unit_quad_x() -> MultirotorParams:
    """The quadrotor of PX4's ControlAllocationSequentialDesaturationTest:
    rotors at (1, 1), (-1, 1), (-1, -1), (1, -1), moment ratios 1, -1, 1, -1,
    1 N each."""
    positions = [[1.0, 1.0, 0.0], [-1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0]]
    return MultirotorParams(
        mass=1.0,
        inertia=np.diag([0.01, 0.01, 0.02]),
        rotors=tuple(
            Rotor(p, s) for p, s in zip(positions, [1, -1, 1, -1], strict=True)
        ),
        thrust_coefficient=1.0,
        moment_constant=1.0,
        max_rotor_speed=1.0,
        rotor_drag_coefficient=0.0,
        body_drag_area=np.zeros(3),
    )


# PX4's PreviousMixingTestsNoAirmode (roll, pitch, yaw, thrust) -> outputs.
PX4_NO_AIRMODE = [
    ((0.000, 0.000, 0.000, 0.100), (0.100000, 0.100000, 0.100000, 0.100000)),
    ((0.000, 0.000, 0.000, 1.000), (1.000000, 1.000000, 1.000000, 1.000000)),
    ((-0.050, 0.000, 0.000, 0.000), (0.000000, 0.000000, 0.000000, 0.000000)),
    ((-0.050, 0.000, 0.000, 0.100), (0.112500, 0.112500, 0.087500, 0.087500)),
    ((-0.050, 0.000, 0.000, 1.000), (1.000000, 1.000000, 0.975000, 0.975000)),
    ((0.050, -0.050, 0.000, 0.450), (0.425000, 0.450000, 0.475000, 0.450000)),
    ((0.050, -0.050, 0.000, 1.000), (0.950000, 0.975000, 1.000000, 0.975000)),
    ((0.050, 0.050, -0.025, 0.100), (0.093750, 0.081250, 0.093750, 0.131250)),
    ((0.050, 0.050, -0.025, 1.000), (0.962500, 0.950000, 0.962500, 1.000000)),
    ((0.000, 0.200, -0.025, 0.100), (0.143750, 0.056250, 0.043750, 0.156250)),
    ((0.000, 0.200, -0.025, 1.000), (0.987500, 0.900000, 0.887500, 1.000000)),
    ((0.200, 0.050, 0.090, 0.100), (0.085000, 0.015000, 0.160000, 0.140000)),
    ((0.200, 0.050, 0.090, 1.000), (0.922500, 0.852500, 0.997500, 0.977500)),
    ((-0.125, 0.020, 0.040, 1.000), (1.000000, 0.970000, 0.927500, 0.917500)),
    ((1.000, 0.000, 0.000, 0.100), (0.000000, 0.000000, 0.200000, 0.200000)),
    ((1.000, 0.000, 0.000, 0.450), (0.200000, 0.200000, 0.700000, 0.700000)),
    ((1.000, 0.000, 0.000, 1.000), (0.500000, 0.500000, 1.000000, 1.000000)),
    ((0.000, -1.000, 0.000, 0.900), (0.500000, 1.000000, 1.000000, 0.500000)),
    ((0.000, 0.000, 1.000, 0.100), (0.200000, 0.000000, 0.200000, 0.000000)),
    ((0.000, 0.000, 1.000, 0.450), (0.700000, 0.200000, 0.700000, 0.200000)),
    ((0.000, 0.000, 1.000, 1.000), (1.000000, 0.700000, 1.000000, 0.700000)),
    ((1.000, 1.000, -1.000, 0.100), (0.200000, 0.000000, 0.000000, 0.200000)),
    ((1.000, 1.000, -1.000, 0.450), (0.100000, 0.100000, 0.000000, 1.000000)),
    ((1.000, 1.000, -1.000, 1.000), (0.200000, 0.000000, 0.200000, 1.000000)),
    ((-1.000, 0.900, -0.900, 0.450), (0.900000, 0.450000, 0.000000, 0.450000)),
    ((-1.000, 0.900, -0.900, 1.000), (0.950000, 0.600000, 0.000000, 0.550000)),
    ((-1.000, 0.900, 0.000, 0.900), (1.000000, 0.550000, 0.050000, 0.500000)),
]


def control(roll, pitch, yaw, thrust) -> np.ndarray:
    setpoint = np.zeros(6)
    setpoint[:3] = roll, pitch, yaw
    setpoint[THRUST_Z] = -thrust
    return setpoint


@pytest.mark.parametrize("command, expected", PX4_NO_AIRMODE)
def test_desaturation_is_px4s_unit_tests(command, expected):
    outputs = allocate(unit_mix(), control(*command))
    np.testing.assert_allclose(outputs, expected, atol=1e-5)


def test_desaturation_named_cases_of_px4s_unit_tests():
    m = unit_mix()
    # Yaw keeps 15 % of headroom above full thrust; thrust is lowered for it.
    np.testing.assert_allclose(
        allocate(m, control(0.0, 0.0, 1.0, 3.2)),
        [1.0, 1.0 - 2.0 * MINIMUM_YAW_MARGIN, 1.0, 1.0 - 2.0 * MINIMUM_YAW_MARGIN],
        atol=1e-6,
    )
    np.testing.assert_allclose(
        allocate(m, control(0.0, 2.0, 0.0, 3.0)), [1.0, 0.0, 0.0, 1.0], atol=1e-6
    )
    # Without airmode no thrust is added: torque alone gives nothing.
    np.testing.assert_allclose(allocate(m, control(1.0, 0.0, 1.0, 0.0)), 0.0)


def test_weak_rotors_are_not_used_to_desaturate():
    """An output that the desaturation vector barely moves (entry below 0.2)
    is not brought back by it, however saturated: PX4 avoids huge gains."""
    setpoint = np.array([1.5, 0.5, 0.5])
    weak = np.array([0.1, 1.0, 1.0])
    assert _desaturation_gain(weak, setpoint, 0.0, 1.0) == 0.0
    strong = np.array([0.5, 1.0, 1.0])
    assert _desaturation_gain(strong, setpoint, 0.0, 1.0) == pytest.approx(-1.0)


def test_unallocated_torque_and_saturation_flags():
    allocation = Allocation.of(IRIS)
    hover = 0.527
    outputs, unallocated = allocation.outputs(control(0.05, -0.02, 0.01, hover))
    np.testing.assert_allclose(unallocated, 0.0, atol=1e-12)
    up, down = saturation_flags(unallocated)
    assert not up.any() and not down.any()
    outputs, unallocated = allocation.outputs(control(3.0, 0.0, 0.0, hover))
    assert np.all((outputs >= 0.0) & (outputs <= 1.0))
    assert unallocated[0] > 0.1  # it could not roll that hard
    up, down = saturation_flags(unallocated)
    assert up[0] and not down[0]
    up, down = saturation_flags(-unallocated)
    assert down[0] and not up[0]


# --- PX4's own flight log -----------------------------------------------------


@pytest.fixture(scope="module")
def sitl() -> dict:
    with np.load(FIXTURE) as data:
        return {key: data[key] for key in data.files}


def flying(sitl: dict) -> np.ndarray:
    """The cycles checked: armed, in offboard mode, in the air, and right after
    a logged cycle (the logger drops one now and then)."""
    return sitl["offboard"] & sitl["armed"] & ~sitl["landed"] & (sitl["dt"] < 0.0045)


def test_the_logs_parameters_are_the_models_defaults(sitl):
    values = dict(zip(sitl["parameter_names"], sitl["parameter_values"], strict=True))
    px4 = PX4RateParams()
    for i, axis in enumerate(("ROLL", "PITCH", "YAW")):
        assert values[f"MC_{axis}RATE_P"] == pytest.approx(px4.p[i])
        assert values[f"MC_{axis}RATE_I"] == pytest.approx(px4.i[i])
        assert values[f"MC_{axis}RATE_D"] == pytest.approx(px4.d[i])
        assert values[f"MC_{axis}RATE_FF"] == pytest.approx(px4.ff[i])
        assert values[f"MC_{axis}RATE_K"] == pytest.approx(px4.k[i])
    assert values["MC_RR_INT_LIM"] == pytest.approx(px4.integral_limit[0])
    assert values["MC_YAW_TQ_CUTOFF"] == pytest.approx(px4.yaw_torque_cutoff)
    assert values["IMU_GYRO_CUTOFF"] == pytest.approx(px4.gyro_cutoff)
    assert values["IMU_DGYRO_CUTOFF"] == pytest.approx(px4.dgyro_cutoff)
    assert values["MC_AIRMODE"] == 0 and values["MC_GC_EN"] == 0
    assert values["MC_BAT_SCALE_EN"] == 0
    assert values["IMU_INTEG_RATE"] == 250  # the loop at 4 ms


def test_gyro_filters_are_px4s(sitl):
    """Every raw gyro sample of each window through the model's filters gives
    PX4's filtered rate within its gyro bias estimate (PX4 subtracts it; here
    up to 3e-4 rad/s) and PX4's angular acceleration within 1e-4 rad/s^2."""
    loop = PX4RateController(IRIS, PX4RateParams(), 0.004)
    gyro, times = sitl["gyro_all"].astype(float), sitl["gyro_all_time"]
    starts = set(np.r_[0, np.where(np.diff(times) > 0.1)[0] + 1].tolist())
    rates, accelerations = np.zeros_like(gyro), np.zeros_like(gyro)
    settled = np.ones(len(gyro), dtype=bool)
    for k in range(len(gyro)):
        if k in starts:
            loop.reset(gyro[k])
            settled[k : k + 50] = False  # 0.2 s to forget the start
        rates[k], accelerations[k] = loop.filter(gyro[k])
    index = sitl["gyro_index"]
    checked = settled[index]
    assert np.sum(checked) > 900
    np.testing.assert_allclose(rates[index][checked], sitl["rate"][checked], atol=3e-4)
    np.testing.assert_allclose(
        accelerations[index][checked], sitl["acceleration"][checked], atol=1e-4
    )


def test_torque_and_integral_are_px4s_cycle_by_cycle(sitl):
    """From PX4's filtered rate, acceleration, integral before the cycle,
    saturation flags and last yaw torque, the model's PID gives PX4's torque
    and integral to float32 rounding, with one of the two setpoints PX4 could
    have used (see riendas.px4log)."""
    px4 = PX4RateParams()
    loop = PX4RateController(IRIS, px4, 0.004)
    cycles = np.where(flying(sitl))[0]
    assert len(cycles) > 1000
    worst_torque = worst_integral = 0.0
    for k in cycles:
        best = None
        for setpoint in (sitl["setpoint"][k], sitl["setpoint_same"][k]):
            loop.integral = sitl["integral_before"][k].astype(float)
            loop.yaw_torque = float(sitl["previous_yaw_torque"][k])
            loop.acceleration = sitl["acceleration"][k].astype(float)
            unallocated = sitl["unallocated"][k].astype(float)
            loop.saturated_up, loop.saturated_down = saturation_flags(
                np.zeros(3) if sitl["achieved"][k] else unallocated
            )
            torque = loop.torque(setpoint, sitl["rate"][k].astype(float), False)
            error = np.max(np.abs(torque - sitl["torque"][k]))
            if best is None or error < best[0]:
                best = (error, np.max(np.abs(loop.integral - sitl["integral"][k])))
        worst_torque = max(worst_torque, best[0])
        worst_integral = max(worst_integral, best[1])
    assert worst_torque < 1e-6
    assert worst_integral < 1e-6


def test_motors_are_px4s_allocation(sitl):
    allocation = Allocation.of(IRIS)
    cycles = np.where(flying(sitl))[0]
    worst = 0.0
    saturated = 0
    for k in cycles:
        outputs, _ = allocation.outputs(
            control(*sitl["torque"][k].astype(float), float(sitl["thrust"][k]))
        )
        worst = max(worst, np.max(np.abs(outputs - sitl["motors"][k])))
        saturated += np.any((outputs <= 0.0) | (outputs >= 1.0))
    assert worst < 1e-6
    assert saturated > 20  # the lap drives the motors to their limits


# --- the closed loop ----------------------------------------------------------


def step_metrics(times, values, target, start) -> tuple[float, float]:
    """Delay to 10 % and rise from 10 % to 90 % of a step [s], interpolated."""

    def first(level: float) -> float:
        after = times >= start
        t, v = times[after], values[after] / target
        k = np.argmax(v >= level)
        if v[k] < level:
            return np.nan
        if k == 0:
            return t[0]
        return t[k - 1] + (level - v[k - 1]) / (v[k] - v[k - 1]) * (t[k] - t[k - 1])

    ten, ninety = first(0.1), first(0.9)
    return ten - start, ninety - ten


def sitl_roll_step(sitl: dict) -> tuple[float, float]:
    """PX4's response in SITL to the 2 rad/s roll step of the fixture, from
    its gyro: (delay, rise) [s]."""
    stepped = np.where(sitl["setpoint_same"][:, 0] > 1.9)[0][0]
    start = float(sitl["time"][stepped])
    times = sitl["gyro_all_time"]
    window = (times >= start - 0.02) & (times <= start + 0.2)
    return step_metrics(times[window], sitl["gyro_all"][window, 0], 2.0, start)


def fly_step(pilot_kind: str, dt: float, axis: int = 0, scale: float = 1.0):
    """The Iris (motor lag on) hovering, then a 2 rad/s step of one body rate
    for 0.2 s at t = 0.5 s: (delay, rise) [s] of its true rate, and its
    altitude change before the step [m]."""
    vehicle = Multirotor(IRIS, motor_lag=True)
    weight = IRIS.mass * GRAVITY
    state = np.zeros(13)
    state[6] = 1.0
    state[2] = -1.0
    hover_speed = np.sqrt(weight / len(IRIS.rotors) / IRIS.thrust_coefficient)
    if pilot_kind == "px4":
        pilot = PX4RatePilot(vehicle, PX4RateParams().scaled(scale), dt)
    else:
        pilot = RatePilot(vehicle, IRIS_RATE_GAINS, dt)
    pilot.thrust_command = weight

    def pre_step(t: float, y: np.ndarray) -> None:
        command = np.zeros(3)
        if 0.5 - 1e-9 <= t < 0.7 - 1e-9:
            command[axis] = 2.0
        pilot.rate_command = command
        pilot(t, y)

    times, states = run(
        vehicle.derivative,
        vehicle.initial_state(state, hover_speed),
        dt,
        0.8,
        pre_step=pre_step,
    )
    before = times < 0.5
    drift = float(np.max(np.abs(states[before, 2] + 1.0)))
    window = times >= 0.48
    delay, rise = step_metrics(times[window], states[window, 10 + axis], 2.0, 0.5)
    return delay, rise, drift


def test_px4s_loop_holds_the_iris_at_hover():
    _, _, drift = fly_step("px4", 0.004)
    assert drift < 1e-6  # the hover thrust holds it exactly


def test_closed_loop_step_is_px4s_in_sitl(sitl):
    """PX4's loop on Jineta's Iris answers a roll step as PX4 does in SITL
    with SIH set up as the Iris (whose motors lag alike but not equally:
    SIH's one thrust lag against the Iris's rotor speeds; measured here:
    delay 19 ms against 21 ms, rise 129 ms against 134 ms)."""
    sitl_delay, sitl_rise = sitl_roll_step(sitl)
    assert 0.015 < sitl_delay < 0.03 and 0.12 < sitl_rise < 0.15
    delay, rise, _ = fly_step("px4", 0.004)
    assert abs(delay - sitl_delay) < 0.005
    assert abs(rise - sitl_rise) < 0.1 * sitl_rise


def test_loop_rate_barely_changes_the_response():
    """At the training's 100 Hz instead of SITL's 250 Hz the response moves by
    less than a millisecond (measured: 0.1 ms in the delay, 0.6 ms in the
    rise), so the environment can keep its step."""
    slow = fly_step("px4", 0.01)
    fast = fly_step("px4", 0.004)
    assert abs(slow[0] - fast[0]) < 0.002
    assert abs(slow[1] - fast[1]) < 0.002


def test_jinetas_own_loop_is_about_twice_as_fast():
    """Why phase 11's policy crashed through PX4 (phase 14, step 7): Jineta's
    rate loop rises in about half PX4's time."""
    jineta = fly_step("jineta", 0.004)
    px4 = fly_step("px4", 0.004)
    assert jineta[1] < 0.6 * px4[1]
    assert jineta[0] < px4[0]


def test_k_speeds_the_loop_up():
    slow = fly_step("px4", 0.004, scale=0.75)
    default = fly_step("px4", 0.004)
    fast = fly_step("px4", 0.004, scale=1.5)
    assert fast[1] < default[1] < slow[1]


def test_yaw_is_slow_through_its_torque_filter():
    delay, rise, _ = fly_step("px4", 0.004, axis=2)
    assert delay > 0.05  # SITL: 75 ms
    assert np.isnan(rise) or rise > 0.15


def test_the_pilot_sends_each_rotor_its_signal():
    """At the hover thrust and no rates, each rotor is sent the hover speed:
    the relative thrust weight / thrust_scale, through THR_MDL_FAC = 1 (speed
    = sqrt(relative) * maximum), gives the weight back."""
    vehicle = Multirotor(IRIS)
    pilot = PX4RatePilot(vehicle, PX4RateParams(), 0.01)
    weight = IRIS.mass * GRAVITY
    pilot.thrust_command = weight
    state = np.zeros(13)
    state[6] = 1.0
    pilot(0.0, state)
    relative = weight / thrust_scale(IRIS)
    expected = np.sqrt(relative) * IRIS.max_rotor_speed
    np.testing.assert_allclose(vehicle.rotor_speed_command, expected, rtol=1e-12)
    thrusts = IRIS.thrust_coefficient * vehicle.rotor_speed_command**2
    assert np.sum(thrusts) == pytest.approx(weight)


def test_the_pilot_takes_off_above_the_weight():
    vehicle = Multirotor(IRIS)
    pilot = PX4RatePilot(vehicle, PX4RateParams(), 0.01, landed=True)
    state = np.zeros(13)
    state[6] = 1.0
    pilot.rate_command = np.array([1.0, 0.0, 0.0])
    pilot.thrust_command = 0.9 * IRIS.mass * GRAVITY
    pilot(0.0, state)
    assert pilot.landed and np.all(pilot.rate_loop.integral == 0.0)
    pilot.thrust_command = 1.1 * IRIS.mass * GRAVITY
    pilot(0.01, state)
    assert not pilot.landed and pilot.rate_loop.integral[0] > 0.0


def test_gyro_noise_reaches_the_loop():
    vehicle = Multirotor(IRIS)
    quiet = PX4RatePilot(vehicle, PX4RateParams(), 0.01)
    noisy = PX4RatePilot(
        vehicle, PX4RateParams(), 0.01, gyro_noise=0.01, rng=np.random.default_rng(1)
    )
    state = np.zeros(13)
    state[6] = 1.0
    for pilot in (quiet, noisy):
        pilot.thrust_command = IRIS.mass * GRAVITY
        pilot(0.0, state)
    assert np.all(quiet.rate_loop.rate == 0.0)
    assert np.any(noisy.rate_loop.rate != 0.0)
