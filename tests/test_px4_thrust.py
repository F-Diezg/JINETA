"""PX4's view of thrust (jinete.px4; riendas.thrust until phase 14b): its
effectiveness matrix and normalised mix against PX4's own unit tests and
hand-computed values, the Iris's normalised thrust, and PX4's motor model."""

import numpy as np
import pytest

from jineta.core.environment import GRAVITY
from jineta.jinete.multirotor import MultirotorParams, Rotor
from jineta.jinete.profiles import IRIS, IRIS_GAINS
from jineta.jinete.px4 import (
    PITCH,
    ROLL,
    THRUST_X,
    THRUST_Y,
    THRUST_Z,
    YAW,
    effectiveness,
    hover_thrust,
    mix,
    motor_signal,
    normalized_mix,
    normalized_thrust,
    relative_thrust,
    relative_thrusts,
    thrust_newtons,
    thrust_scale,
)
from jineta.picadero.spaces import autopilot_envelope


def unit_rotors(positions, spins, moment_constant=0.05) -> MultirotorParams:
    """A vehicle whose rotors give 1 N at full speed, like the geometries of
    PX4's unit tests (ct = 1)."""
    return MultirotorParams(
        mass=1.0,
        inertia=np.diag([0.01, 0.01, 0.02]),
        rotors=tuple(Rotor(p, s) for p, s in zip(positions, spins, strict=True)),
        thrust_coefficient=1.0,
        moment_constant=moment_constant,
        max_rotor_speed=1.0,
        rotor_drag_coefficient=0.0,
        body_drag_area=np.zeros(3),
    )


# PX4's ActuatorEffectivenessRotorsTest.cpp, QuadrotorX: positions (+-1, +-1),
# km +0.05 (counter-clockwise) for rotors 0 and 1, -0.05 for 2 and 3.
QUAD_X = unit_rotors(
    [[1.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0]],
    [+1, +1, -1, -1],
)


def test_quadrotor_x_effectiveness_is_px4s_unit_test():
    expected = np.array(
        [
            [-1.0, 1.0, 1.0, -1.0],
            [1.0, -1.0, 1.0, -1.0],
            [0.05, 0.05, -0.05, -0.05],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0],
        ]
    )
    np.testing.assert_allclose(effectiveness(QUAD_X), expected, atol=1e-15)


def test_hexarotor_x_effectiveness_is_px4s_unit_test():
    # PX4's ActuatorEffectivenessRotorsTest.cpp, HexarotorX.
    hexa = unit_rotors(
        [
            [0.0, 0.5, 0.0],
            [0.0, -0.5, 0.0],
            [0.43, -0.25, 0.0],
            [-0.43, 0.25, 0.0],
            [0.43, 0.25, 0.0],
            [-0.43, -0.25, 0.0],
        ],
        [-1, +1, -1, +1, +1, -1],
    )
    expected = np.array(
        [
            [-0.5, 0.5, 0.25, -0.25, -0.25, 0.25],
            [0.0, 0.0, 0.43, -0.43, 0.43, -0.43],
            [-0.05, 0.05, -0.05, 0.05, 0.05, -0.05],
            np.zeros(6),
            np.zeros(6),
            -np.ones(6),
        ]
    )
    np.testing.assert_allclose(effectiveness(hexa), expected, atol=1e-15)


def test_iris_effectiveness_is_its_own_allocation_at_full_thrust():
    # Two derivations: PX4's (moments of a force along -z) and the vehicle
    # model's allocation (wrench [T, Mx, My, Mz] per newton of each rotor).
    b = effectiveness(IRIS)
    a = IRIS.allocation * IRIS.max_rotor_thrust
    np.testing.assert_allclose(b[ROLL], a[1], atol=1e-14)
    np.testing.assert_allclose(b[PITCH], a[2], atol=1e-14)
    np.testing.assert_allclose(b[YAW], a[3], atol=1e-14)
    np.testing.assert_allclose(b[THRUST_Z], -a[0], atol=1e-14)
    np.testing.assert_array_equal(b[THRUST_X], 0.0)
    np.testing.assert_array_equal(b[THRUST_Y], 0.0)


def test_quadrotor_x_mix_by_hand():
    # The pseudo-inverse of the square X: roll and pitch columns +-1/4, yaw
    # +-1/(4 km) = +-5, thrust -1/4 each. Normalised: roll and pitch by
    # sqrt((4 / 16) / (4 / 2)) = 1 / sqrt(8), so +-1/sqrt(2); yaw by its
    # largest entry, +-1; thrust by the mean size, -1.
    m = mix(QUAD_X)
    r = 1.0 / np.sqrt(2.0)
    np.testing.assert_allclose(m[:, ROLL], [-r, r, r, -r], rtol=1e-12)
    np.testing.assert_allclose(m[:, PITCH], [r, -r, r, -r], rtol=1e-12)
    np.testing.assert_allclose(m[:, YAW], [1.0, 1.0, -1.0, -1.0], rtol=1e-12)
    np.testing.assert_allclose(m[:, THRUST_Z], [-1.0] * 4, rtol=1e-12)
    np.testing.assert_array_equal(m[:, THRUST_X], 0.0)
    np.testing.assert_array_equal(m[:, THRUST_Y], 0.0)


def test_mix_scales_but_does_not_couple_the_axes():
    # B @ mix: each axis the mix commands produces that axis alone (a diagonal
    # with the inverse of each axis's normalisation), for the Iris's uneven
    # arms (0.22 m in front, 0.20 m behind).
    product = effectiveness(IRIS) @ mix(IRIS)
    used = [ROLL, PITCH, YAW, THRUST_Z]
    block = product[np.ix_(used, used)]
    off_diagonal = block - np.diag(np.diag(block))
    np.testing.assert_allclose(off_diagonal, 0.0, atol=1e-12)
    assert np.all(np.diag(block)[:3] > 0.0)
    # A normalised thrust of 1 is all four rotors at full thrust, along -z.
    assert block[3, 3] == pytest.approx(4.0 * IRIS.max_rotor_thrust, rel=1e-12)


def test_small_entries_are_zero():
    m = normalized_mix([[1.0, 1e-6], [0.0, 1.0], *np.zeros((4, 2))])
    assert np.all((m == 0.0) | (np.abs(m) >= 1e-3))


def test_iris_rotors_each_give_the_normalised_thrust():
    for t in (0.0, 0.3, 0.5274, 1.0):
        np.testing.assert_allclose(relative_thrusts(IRIS, t), t, rtol=1e-12)


def test_torque_alone_leaves_the_collective_thrust():
    for torque in ([0.2, 0.0, 0.0], [0.0, -0.3, 0.0], [0.0, 0.0, 0.1]):
        extra = relative_thrusts(IRIS, 0.5, torque) - relative_thrusts(IRIS, 0.5)
        wrench = effectiveness(IRIS) @ extra
        assert np.sum(extra) == pytest.approx(0.0, abs=1e-12)
        axis = int(np.argmax(np.abs(torque)))
        others = [ax for ax in (ROLL, PITCH, YAW) if ax != axis]
        np.testing.assert_allclose(wrench[others], 0.0, atol=1e-12)
        assert np.sign(wrench[axis]) == np.sign(torque[axis])


def test_iris_thrust_scale_and_hover():
    # 4 rotors x 5.84e-6 x 1100^2 = 28.2656 N; hover 1.52 x 9.80665 / that.
    full = 4 * 5.84e-6 * 1100.0**2
    assert thrust_scale(IRIS) == pytest.approx(full, rel=1e-12)
    assert hover_thrust(IRIS) == pytest.approx(1.52 * GRAVITY / full, rel=1e-12)
    assert hover_thrust(IRIS) == pytest.approx(0.52736, abs=1e-5)


def test_newtons_and_normalised_thrust_are_inverse():
    forces = np.array([0.0, 2.8, 14.9, 28.2656])
    t = normalized_thrust(forces, IRIS)
    np.testing.assert_allclose(thrust_newtons(t, IRIS), forces, rtol=1e-12)
    assert normalized_thrust(56.5312, IRIS) == pytest.approx(2.0, rel=1e-6)


def test_the_autopilots_envelope_is_10_to_90_percent():
    limits = autopilot_envelope(IRIS, IRIS_GAINS)
    assert normalized_thrust(limits.thrust_min, IRIS) == pytest.approx(0.1)
    assert normalized_thrust(limits.thrust_max, IRIS) == pytest.approx(0.9)


@pytest.mark.parametrize("factor", [0.0, 0.3, 0.7, 1.0])
def test_motor_signal_inverts_the_motor_model(factor):
    x = np.linspace(0.0, 1.0, 11)
    s = motor_signal(x, factor)
    np.testing.assert_allclose(relative_thrust(s, factor), x, atol=1e-12)
    assert s[0] == 0.0 and s[-1] == pytest.approx(1.0)
    # The negative branch (a reversible motor) mirrors the positive one.
    np.testing.assert_allclose(motor_signal(-x, factor), -s, atol=1e-12)


def test_motor_signal_at_the_ends_of_the_model():
    x = np.array([0.04, 0.25, 0.81])
    np.testing.assert_allclose(motor_signal(x, 0.0), x)  # linear: no change
    np.testing.assert_allclose(motor_signal(x, 1.0), [0.2, 0.5, 0.9])  # square root


def test_a_rotor_whose_speed_follows_the_signal_is_factor_one():
    # Jineta's rotor driven at speed = signal x max speed: thrust k_T w^2, so
    # its relative thrust is the signal squared, THR_MDL_FAC = 1 exactly.
    s = np.linspace(0.0, 1.0, 21)
    speed = s * IRIS.max_rotor_speed
    relative = IRIS.thrust_coefficient * speed**2 / IRIS.max_rotor_thrust
    np.testing.assert_allclose(relative_thrust(s, 1.0), relative, rtol=1e-12)
    np.testing.assert_allclose(motor_signal(relative, 1.0), s, atol=1e-12)


def test_bad_factor():
    with pytest.raises(ValueError, match="factor"):
        motor_signal(0.5, 1.2)
    with pytest.raises(ValueError, match="factor"):
        relative_thrust(0.5, -0.1)


def test_roll_and_pitch_share_one_scale():
    # The Iris's roll arms (0.20-0.22 m) are longer than its pitch arms (0.13
    # m): PX4 normalises both columns by the larger of their two scales, so a
    # unit roll torque and a unit pitch torque are the same fraction of
    # thrust differences, and B @ mix gives them different moments.
    m = mix(IRIS)
    product = effectiveness(IRIS) @ m
    roll_scale = 1.0 / product[ROLL, ROLL]
    pitch_scale = 1.0 / product[PITCH, PITCH]
    assert roll_scale == pytest.approx(pitch_scale, rel=1e-12)
    raw = np.linalg.pinv(effectiveness(IRIS))
    assert np.max(np.abs(m[:, PITCH])) == pytest.approx(1.0 / np.sqrt(2.0), rel=1e-12)
    assert np.max(np.abs(m[:, ROLL])) < np.max(np.abs(m[:, PITCH]))
    np.testing.assert_allclose(m[:, ROLL] * roll_scale, raw[:, ROLL], atol=1e-3)
