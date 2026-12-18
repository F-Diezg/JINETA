"""PX4's SIH and allocation set up as the Iris (riendas.sih), and PX4's
parameters over MAVLink (riendas.mavlink.set_parameters, against the stand-in):
each number by hand, SIH's forces against Jineta's at hover and in a roll,
PX4's allocation from the parameters against jinete.px4, integers encoded
bytewise as PX4 does."""

import socket
import struct
from pathlib import Path

import numpy as np
import pytest

from jineta.campo.course import load_course
from jineta.core.environment import GRAVITY
from jineta.jinete.profiles import IRIS
from jineta.jinete.px4 import effectiveness, hover_thrust, normalized_mix
from jineta.picadero.drone import IRIS_DRONE
from riendas.sih import (
    INTEGER_PARAMETERS,
    drone_parameters,
    hover_rotor_speed,
    parameters,
    px4_parameters,
    sih_parameters,
)

ROOT = Path(__file__).resolve().parent.parent
COURSE = load_course(ROOT / "courses" / "first_course.yaml")


def test_sih_as_the_iris_by_hand():
    p = sih_parameters(IRIS)
    t_max = 5.84e-6 * 1100.0**2  # 7.0664 N
    assert p["SIH_MASS"] == 1.52
    assert (p["SIH_IXX"], p["SIH_IYY"], p["SIH_IZZ"]) == (0.029125, 0.029125, 0.055225)
    assert p["SIH_T_MAX"] == pytest.approx(t_max, rel=1e-12)
    assert p["SIH_Q_MAX"] == pytest.approx(0.06 * t_max, rel=1e-12)
    assert p["SIH_L_ROLL"] == pytest.approx(0.21)  # (0.22 + 0.20 + 0.22 + 0.20) / 4
    assert p["SIH_L_PITCH"] == pytest.approx(0.13)
    # Rotor drag at hover: 4 x 0.000175 x sqrt(1.52 g / 4 / 5.84e-6).
    w_hover = np.sqrt(1.52 * GRAVITY / 4 / 5.84e-6)
    assert hover_rotor_speed(IRIS) == pytest.approx(w_hover, rel=1e-12)
    assert p["SIH_KDV"] == pytest.approx(4 * 0.000175 * w_hover, rel=1e-12)
    assert p["SIH_KDV"] == pytest.approx(0.559, abs=1e-3)
    assert p["SIH_KDW"] == 0.0
    assert p["SIH_T_TAU"] == pytest.approx((0.0125 + 0.025) / 2)


def sih_wrench(p, u):
    """SIH's quadrotor (sih.cpp, generate_force_and_torques): thrust and
    moments of motor commands u (4,) in [0, 1]."""
    t, q = p["SIH_T_MAX"], p["SIH_Q_MAX"]
    return np.array(
        [
            t * np.sum(u),
            p["SIH_L_ROLL"] * t * (-u[0] + u[1] + u[2] - u[3]),
            p["SIH_L_PITCH"] * t * (u[0] - u[1] + u[2] - u[3]),
            q * (u[0] + u[1] - u[2] - u[3]),
        ]
    )


def test_sih_and_jineta_at_hover_in_pitch_and_in_yaw():
    p = sih_parameters(IRIS)
    h = hover_thrust(IRIS)
    u = np.full(4, h)
    jineta = IRIS.wrench(u * IRIS.max_rotor_thrust)
    np.testing.assert_allclose(sih_wrench(p, u), jineta, atol=1e-12)
    assert sih_wrench(p, u)[0] == pytest.approx(1.52 * GRAVITY, rel=1e-12)
    # Pitch: the same arms (0.13 m) in both models.
    u = h + np.array([0.05, -0.05, 0.05, -0.05])
    np.testing.assert_allclose(
        sih_wrench(p, u), IRIS.wrench(u * IRIS.max_rotor_thrust), atol=1e-12
    )
    # Yaw: the same torque; on the Iris the uneven arms (0.22 m in front,
    # 0.20 m behind) also roll it a little (0.014 N m), SIH's equal arms not.
    u = h + np.array([0.05, 0.05, -0.05, -0.05])
    sih, jineta = sih_wrench(p, u), IRIS.wrench(u * IRIS.max_rotor_thrust)
    np.testing.assert_allclose(sih[[0, 2, 3]], jineta[[0, 2, 3]], atol=1e-12)
    assert sih[1] == 0.0 and jineta[1] == pytest.approx(-0.0141328, abs=1e-6)


def test_sih_roll_uses_the_mean_arm():
    # The Iris's roll arms differ (0.22 m, 0.20 m); SIH has one, the mean: a
    # roll command gives the same moment as Jineta's within 5 %.
    p = sih_parameters(IRIS)
    u = hover_thrust(IRIS) + np.array([-0.05, 0.05, 0.05, -0.05])
    sih, jineta = sih_wrench(p, u)[1], IRIS.wrench(u * IRIS.max_rotor_thrust)[1]
    assert sih == pytest.approx(jineta, rel=0.05)


def px4_effectiveness(values):
    """PX4's effectiveness built from its CA_ROTOR parameters as PX4 does."""
    columns = []
    for i in range(int(values["CA_ROTOR_COUNT"])):
        position = np.array([values[f"CA_ROTOR{i}_P{a}"] for a in "XYZ"])
        ct, km = values[f"CA_ROTOR{i}_CT"], values[f"CA_ROTOR{i}_KM"]
        axis = np.array([0.0, 0.0, -1.0])
        moment = ct * np.cross(position, axis) - ct * km * axis
        columns.append(np.concatenate([moment, ct * axis]))
    return np.array(columns).T


def test_px4s_allocation_from_the_parameters_is_riendas():
    values = px4_parameters(IRIS)
    np.testing.assert_allclose(
        px4_effectiveness(values), effectiveness(IRIS), atol=1e-12
    )
    mix = normalized_mix(px4_effectiveness(values))
    np.testing.assert_allclose(mix[:, 5], -1.0, atol=1e-12)
    assert values["MPC_THR_HOVER"] == pytest.approx(hover_thrust(IRIS))
    assert values["THR_MDL_FAC"] == 0.0
    assert (values["COM_RC_IN_MODE"], values["COM_OBL_RC_ACT"]) == (4, 4)


def test_every_integer_parameter_is_named():
    for name, value in drone_parameters(IRIS_DRONE).items():
        if name in INTEGER_PARAMETERS:
            assert float(value).is_integer()


# ---- over MAVLink -------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_integers_travel_bytewise():
    pytest.importorskip("pymavlink")
    from riendas.mavlink import MAV, decode_parameter, encode_parameter

    value, kind = encode_parameter(4, integer=True)
    assert kind == MAV.MAV_PARAM_TYPE_INT32
    assert struct.pack("<f", value) == struct.pack("<i", 4)
    assert decode_parameter(value, kind) == 4.0
    value, kind = encode_parameter(0.527, integer=False)
    assert (value, kind) == (0.527, MAV.MAV_PARAM_TYPE_REAL32)


def test_parameters_set_and_confirmed_by_the_stand_in():
    pytest.importorskip("pymavlink")
    from riendas.mavlink import Link, set_parameters
    from riendas.standin import StandIn

    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(COURSE, f"udpout:127.0.0.1:{port}")
    clock = [0.0]

    def sleep(dt):
        clock[0] += dt
        stand_in.advance(dt)

    values = drone_parameters(IRIS_DRONE)  # SIH, the allocation, the rate loop
    try:
        refused = set_parameters(
            link, values, INTEGER_PARAMETERS, clock=lambda: clock[0], sleep=sleep
        )
    finally:
        link.close()
        stand_in.close()
    assert refused == set()
    for name, value in values.items():
        assert stand_in.parameters[name] == pytest.approx(np.float32(value))
    assert stand_in.parameters["COM_RC_IN_MODE"] == 4.0  # an integer, decoded


def test_a_parameter_nobody_confirms():
    pytest.importorskip("pymavlink")
    from riendas.mavlink import Link, set_parameters
    from riendas.standin import StandIn

    # PX4 does not answer a name it does not have (a misspelt one, or a
    # parameter of a module the build leaves out).
    port = free_port()
    link = Link(f"udpin:127.0.0.1:{port}")
    stand_in = StandIn(
        COURSE, f"udpout:127.0.0.1:{port}", unknown=frozenset({"SIH_MASS"})
    )
    clock = [0.0]

    def sleep(dt):
        clock[0] += dt
        stand_in.advance(dt)

    try:
        refused = set_parameters(
            link,
            {"SIH_MASS": 1.52, "SIH_T_MAX": 7.0},
            clock=lambda: clock[0],
            sleep=sleep,
            timeout=2.0,
        )
    finally:
        link.close()
        stand_in.close()
    assert refused == {"SIH_MASS"}


# The type of every parameter riendas sets, as PX4 declares it (parameters.xml
# of PX4's px4_sitl_sih build, main at commit b5f21ea): PX4 takes a parameter
# only with its own type.
PX4_INT32 = ["CA_ROTOR_COUNT", "COM_OBL_RC_ACT", "COM_RC_IN_MODE", "SIH_VEHICLE_TYPE"]
PX4_FLOAT = [
    "CA_ROTOR0_CT",
    "CA_ROTOR0_KM",
    "CA_ROTOR0_PX",
    "CA_ROTOR0_PY",
    "CA_ROTOR0_PZ",
    "CA_ROTOR1_CT",
    "CA_ROTOR1_KM",
    "CA_ROTOR1_PX",
    "CA_ROTOR1_PY",
    "CA_ROTOR1_PZ",
    "CA_ROTOR2_CT",
    "CA_ROTOR2_KM",
    "CA_ROTOR2_PX",
    "CA_ROTOR2_PY",
    "CA_ROTOR2_PZ",
    "CA_ROTOR3_CT",
    "CA_ROTOR3_KM",
    "CA_ROTOR3_PX",
    "CA_ROTOR3_PY",
    "CA_ROTOR3_PZ",
    "MPC_THR_HOVER",
    "SIH_IXX",
    "SIH_IXY",
    "SIH_IXZ",
    "SIH_IYY",
    "SIH_IYZ",
    "SIH_IZZ",
    "SIH_KDV",
    "SIH_KDW",
    "SIH_L_PITCH",
    "SIH_L_ROLL",
    "SIH_MASS",
    "SIH_Q_MAX",
    "SIH_T_MAX",
    "SIH_T_TAU",
    "THR_MDL_FAC",
]


def test_every_parameter_exists_in_px4_with_its_type():
    names = set(parameters(IRIS))
    assert names == set(PX4_INT32) | set(PX4_FLOAT)
    assert set(PX4_INT32) == INTEGER_PARAMETERS
