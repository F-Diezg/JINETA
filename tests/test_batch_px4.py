"""PX4's rate loop for many drones (escuadron.px4): every drone against the
reference (jinete.px4) cycle by cycle and in closed flight, its own K factor
as the reference's scaled parameters, its own memory, and the pilot's
commands to each drone's rotors."""

import dataclasses

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.core.integrators import rk4_step
from jineta.core.rigid_body import normalize_attitude
from jineta.core.simulation import run
from jineta.escuadron.multirotor import BatchMultirotor
from jineta.escuadron.px4 import (
    BatchPX4RateController,
    BatchPX4RatePilot,
    _desaturation_gains,
    allocate,
)
from jineta.escuadron.rigid_body import normalize_attitudes
from jineta.jinete.multirotor import Multirotor
from jineta.jinete.profiles import IRIS
from jineta.jinete.px4 import (
    PX4RateController,
    PX4RateParams,
    PX4RatePilot,
    _desaturation_gain,
    mix,
    motor_signal,
    thrust_scale,
)
from jineta.jinete.px4 import allocate as reference_allocate

DT = 0.01
WEIGHT = IRIS.mass * GRAVITY
PX4 = PX4RateParams()


def hovering_states(rng: np.random.Generator, n: int) -> np.ndarray:
    """n drones 10 m up, nearly level, turning at up to ~1 rad/s."""
    states = np.zeros((n, 13))
    states[:, 0:2] = rng.normal(size=(n, 2))
    states[:, 2] = -10.0
    states[:, 6] = 1.0
    states[:, 7:10] = rng.normal(size=(n, 3)) * 0.05
    states[:, 6:10] /= np.linalg.norm(states[:, 6:10], axis=1, keepdims=True)
    states[:, 10:13] = rng.normal(size=(n, 3)) * 0.5
    return states


def test_allocation_matches_the_reference_drone_by_drone():
    """Random controls, many of them saturating (thrusts up to 1.2, torques
    up to 2): each drone's outputs are the reference's exactly."""
    rng = np.random.default_rng(0)
    m = mix(IRIS)
    controls = np.zeros((500, 6))
    controls[:, :3] = rng.uniform(-2.0, 2.0, (500, 3)) * rng.uniform(0, 1, (500, 1))
    controls[:, 5] = -rng.uniform(0.0, 1.2, 500)
    batch = allocate(m, controls)
    for i in range(500):
        np.testing.assert_array_equal(batch[i], reference_allocate(m, controls[i]))
    clipped = np.clip(batch, 0.0, 1.0)
    assert np.sum(np.any((clipped == 0.0) | (clipped == 1.0), axis=1)) > 100


def test_desaturation_gains_skip_weak_rotors_as_the_reference():
    """A vector with a weak entry (below 0.2), as a hexarotor's can have: the
    gains are the reference's, which leaves that rotor out."""
    rng = np.random.default_rng(2)
    vector = np.array([0.1, -0.5, 0.9, -1.0])
    setpoints = rng.uniform(-0.5, 1.5, (200, 4))
    gains = _desaturation_gains(vector, setpoints, 0.0, 1.0)
    for i in range(200):
        assert gains[i] == _desaturation_gain(vector, setpoints[i], 0.0, 1.0)
    only_weak = np.array([[1.8, 0.5, 0.5, 0.5]])
    assert _desaturation_gains(vector, only_weak, 0.0, 1.0)[0] == 0.0


def test_updates_match_the_reference_cycle_by_cycle():
    """200 cycles of random setpoints, thrusts and gyro samples, some drones
    landed, each with its own K factor: every drone's outputs and memory are
    its reference's (parameters scaled by its factor) within 1e-12."""
    rng = np.random.default_rng(1)
    n = 16
    batch = BatchPX4RateController(IRIS, PX4, 0.004, n)
    batch.k_factor = rng.uniform(0.6, 1.6, n)
    references = [PX4RateController(IRIS, PX4.scaled(f), 0.004) for f in batch.k_factor]
    landed = rng.uniform(size=n) < 0.25
    for _ in range(200):
        setpoints = rng.normal(size=(n, 3)) * 3.0
        thrusts = rng.uniform(0.1, 1.0, n)
        gyros = rng.normal(size=(n, 3))
        outputs = batch.update(setpoints, thrusts, gyros, landed)
        for i, reference in enumerate(references):
            expected = reference.update(setpoints[i], thrusts[i], gyros[i], landed[i])
            np.testing.assert_allclose(outputs[i], expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                batch.integral[i], reference.integral, rtol=0, atol=1e-12
            )
            np.testing.assert_array_equal(batch.saturated_up[i], reference.saturated_up)
    assert np.any(batch.saturated_up) and np.any(batch.integral != 0.0)
    np.testing.assert_array_equal(batch.integral[landed], 0.0)


def fly_batch(n, start, commands, steps, k_factor):
    vehicles = BatchMultirotor(IRIS, n)
    pilot = BatchPX4RatePilot(vehicles, PX4, DT)
    pilot.rate_loop.k_factor = k_factor
    states = start.copy()
    history = [states]
    for k in range(steps):
        pilot.rate_command, pilot.thrust_command = commands(k)
        pilot(k * DT, states)
        states = normalize_attitudes(rk4_step(vehicles.derivative, k * DT, states, DT))
        history.append(states)
    return np.array(history)


def reference_flight(start, rates, thrusts, steps, k_factor):
    vehicle = Multirotor(IRIS)
    pilot = PX4RatePilot(vehicle, PX4.scaled(k_factor), DT)
    k = 0

    def pre_step(t, state):
        nonlocal k
        pilot.rate_command, pilot.thrust_command = rates[k // 50], thrusts[k // 50]
        pilot(t, state)
        k += 1

    _, states = run(
        vehicle.derivative,
        start,
        DT,
        steps * DT,
        pre_step=pre_step,
        post_step=normalize_attitude,
    )
    return states


def test_closed_loop_flights_match_the_reference():
    """3 s of flight with commands that change every 0.5 s, every drone its
    own and its own K factor: each follows its reference flight within 1e-9."""
    rng = np.random.default_rng(3)
    n, steps = 8, 300
    start = hovering_states(rng, n)
    rates = rng.normal(size=(6, n, 3)) * 1.5
    thrusts = WEIGHT * rng.uniform(0.8, 1.2, size=(6, n))
    k_factor = rng.uniform(0.7, 1.4, n)
    history = fly_batch(
        n, start, lambda k: (rates[k // 50], thrusts[k // 50]), steps, k_factor
    )
    for i in range(n):
        states = reference_flight(
            start[i], rates[:, i], thrusts[:, i], steps, k_factor[i]
        )
        np.testing.assert_allclose(history[:, i], states, rtol=0, atol=1e-9)


@pytest.mark.parametrize("drones", [[0, 2], np.array([False, True, True, False])])
def test_reset_forgets_only_the_chosen_drones(drones):
    rng = np.random.default_rng(4)
    loop = BatchPX4RateController(IRIS, PX4, DT, 4)
    for _ in range(10):
        loop.update(
            rng.normal(size=(4, 3)),
            np.full(4, 0.5),
            rng.normal(size=(4, 3)),
            np.zeros(4, bool),
        )
    before = {
        name: getattr(loop, name).copy() for name in ("integral", "rate", "yaw_torque")
    }
    loop.reset(drones)
    chosen = np.zeros(4, dtype=bool)
    chosen[np.asarray(drones)] = True
    for name, values in before.items():
        now = getattr(loop, name)
        np.testing.assert_array_equal(now[chosen], 0.0)
        np.testing.assert_array_equal(now[~chosen], values[~chosen])
    np.testing.assert_array_equal(loop.delay[:, chosen], 0.0)


def test_pilot_sends_each_drone_its_own_maximum_speed_and_takes_off():
    """Each rotor gets the signal for its relative thrust times its drone's
    maximum speed (a drone with a weaker battery turns slower for the same
    signal); a landed drone takes off above the profile's weight."""
    vehicles = BatchMultirotor(IRIS, 3)
    vehicles.set_parameters([1], max_rotor_speed=[0.9 * IRIS.max_rotor_speed])
    pilot = BatchPX4RatePilot(vehicles, PX4, DT, landed=[True, True, False])
    pilot.thrust_command = np.array([0.9, 1.1, 1.0]) * WEIGHT
    states = np.zeros((3, 13))
    states[:, 6] = 1.0
    pilot(0.0, states)
    np.testing.assert_array_equal(pilot.landed, [True, False, False])
    relative = pilot.thrust_command / thrust_scale(IRIS)
    signal = motor_signal(relative, 1.0)
    maximum = np.array([1.0, 0.9, 1.0]) * IRIS.max_rotor_speed
    np.testing.assert_allclose(
        vehicles.rotor_speed_command,
        (signal * maximum)[:, None] * np.ones(4),
        rtol=1e-12,
    )


def test_gyro_noise_is_drawn_per_drone_from_the_pilots_generator():
    def outputs(seed):
        vehicles = BatchMultirotor(IRIS, 4)
        pilot = BatchPX4RatePilot(
            vehicles, PX4, DT, gyro_noise=0.02, rng=np.random.default_rng(seed)
        )
        pilot.thrust_command = np.full(4, WEIGHT)
        states = np.zeros((4, 13))
        states[:, 6] = 1.0
        pilot(0.0, states)
        return pilot.rate_loop.rate.copy()

    np.testing.assert_array_equal(outputs(5), outputs(5))
    noisy = outputs(5)
    assert np.all(noisy != 0.0) and not np.allclose(noisy[0], noisy[1])


def test_rejects_invalid_period_and_size():
    with pytest.raises(ValueError):
        BatchPX4RateController(IRIS, PX4, 0.0, 2)
    with pytest.raises(ValueError):
        BatchPX4RateController(IRIS, PX4, DT, 0)
    assert dataclasses.is_dataclass(BatchPX4RateController)
