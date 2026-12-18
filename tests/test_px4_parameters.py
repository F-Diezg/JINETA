"""A real drone's PX4 parameters (picadero.px4_parameters, phase 15): a
QGroundControl parameter file and a PX4 airframe file read; the rate loop
taken from them, and refused when it uses what the model leaves out; PX4's
allocation checked against the profile's rotors; what differs without changing
the allocation noted; a drone file that names its PX4 file; SIH and PX4's rate
loop set from a drone (riendas.sih)."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from jineta.jinete.profiles import IRIS
from jineta.jinete.px4 import PX4RateParams, hover_thrust
from jineta.picadero.drone import (
    IRIS_DRONE,
    DroneError,
    drone_from_dict,
    load_drone,
    px4_file,
)
from jineta.picadero.px4_parameters import (
    NOT_MODELLED,
    ParameterFileError,
    check_geometry,
    notes,
    rate_loop,
    read_parameters,
)
from riendas.sih import drone_parameters, parameters, px4_parameters

ROOT = Path(__file__).resolve().parent.parent

# As QGroundControl saves them (ParameterManager::writeParametersToStream):
# float32 values printed in full, MAVLink's types (9 float, 6 integer).
QGC_FILE = """\
# Onboard parameters for Vehicle 1
#
# Stack: PX4 Pro
# Vehicle: Multi-Rotor
# Version: 1.15.0 dev
# Git Revision: b5f21ea
#
# Vehicle-Id Component-Id Name Value Type
1\t1\tCA_ROTOR_COUNT\t4\t6
1\t1\tIMU_GYRO_CUTOFF\t30\t9
1\t1\tMC_AIRMODE\t0\t6
1\t1\tMC_ROLLRATE_K\t1.20000004768371582\t9
1\t1\tMC_ROLLRATE_P\t0.150000005960464478\t9
1\t1\tMC_YAWRATE_P\t0.25\t9
1\t1\tMPC_THR_HOVER\t0.5\t9
1\t1\tTHR_MDL_FAC\t0.300000011920928955\t9
1\t1\tMC_YAWRATE_P\t0.30000001192092896\t9
"""

# As PX4's airframe files set a vehicle's defaults (a shell script).
AIRFRAME_FILE = """\
#!/bin/sh
# @name A quadrotor
. ${R}etc/init.d/rc.mc_defaults
PX4_SIMULATOR=${PX4_SIMULATOR:=gz}
param set-default CA_ROTOR_COUNT 4
param set-default MC_PITCHRATE_K 0.9
param set MC_YR_INT_LIM 0.2
"""


DELETE = object()


def written(tmp_path: Path, text: str, name: str = "drone.params") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


# ---- reading ----------------------------------------------------------------------


def test_a_qgroundcontrol_file_is_read(tmp_path):
    values = read_parameters(written(tmp_path, QGC_FILE))
    assert values["CA_ROTOR_COUNT"] == 4.0
    assert values["MC_ROLLRATE_K"] == pytest.approx(1.2, rel=1e-7)
    assert values["MC_YAWRATE_P"] == pytest.approx(0.3, rel=1e-7)  # the last one
    assert len(values) == 8


def test_an_airframe_file_is_read(tmp_path):
    values = read_parameters(written(tmp_path, AIRFRAME_FILE, "4001_quad"))
    assert values == {
        "CA_ROTOR_COUNT": 4.0,
        "MC_PITCHRATE_K": 0.9,
        "MC_YR_INT_LIM": 0.2,
    }


@pytest.mark.parametrize(
    "text, message",
    [
        ("# nothing\n", "no PX4 parameters"),
        ("1\t1\tMC_ROLLRATE_P\t0.15\n", "expected vehicle, component, name"),
        ("1\t1\tMC_ROLLRATE_P\tfast\t9\n", "MC_ROLLRATE_P is not a number"),
        ("param set-default MC_ROLLRATE_P\n", ":1: 'param set-default"),
    ],
)
def test_a_broken_file_says_where(tmp_path, text, message):
    with pytest.raises(ParameterFileError, match=message):
        read_parameters(written(tmp_path, text))


# ---- the rate loop ----------------------------------------------------------------


def test_the_rate_loop_takes_its_names_and_keeps_the_defaults(tmp_path):
    loop = rate_loop(read_parameters(written(tmp_path, QGC_FILE)))
    default = PX4RateParams()
    assert loop.k[0] == pytest.approx(1.2, rel=1e-7) and loop.k[1:] == (1.0, 1.0)
    assert loop.p[2] == pytest.approx(0.3, rel=1e-7)
    assert loop.gyro_cutoff == 30.0
    assert loop.i == default.i and loop.d == default.d
    assert loop.thrust_model_factor == 1.0  # the drone's 0.3 is its motors'


@pytest.mark.parametrize("name", sorted(NOT_MODELLED))
def test_a_loop_the_model_leaves_out_is_refused(name):
    values = {"MC_ROLLRATE_P": 0.15, name: 1.0}
    with pytest.raises(ParameterFileError, match=f"{name} = 1: Jineta's model"):
        rate_loop(values)
    assert rate_loop({name: NOT_MODELLED[name]}) == PX4RateParams()


# ---- PX4's allocation against the profile -----------------------------------------


def test_the_iris_allocation_is_the_profiles_frame():
    check_geometry(px4_parameters(IRIS), IRIS)  # riendas.sih sets the profile's
    check_geometry({}, IRIS)  # nothing to check


@pytest.mark.parametrize(
    "name, value, message",
    [
        ("CA_ROTOR_COUNT", 6, "the profile has 4 rotors"),
        ("CA_ROTOR1_PY", -0.20 + 0.025, "mixes yaw for rotor 0 as 0.852"),
        ("CA_ROTOR2_PX", 0.13 - 0.025, "the same frame, in the same motor order"),
        ("CA_ROTOR3_KM", 0.05, "rotor 3 of the profile turns cw"),
        ("CA_ROTOR0_AX", 0.3, "a tilted rotor is not modelled"),
        ("CA_ROTOR2_PY", DELETE, "CA_ROTOR2_PY: missing"),
    ],
)
def test_another_frame_is_refused(name, value, message):
    values = px4_parameters(IRIS)
    if value is DELETE:
        del values[name]
    else:
        values[name] = value
    with pytest.raises(ParameterFileError, match=message):
        check_geometry(values, IRIS)


def test_the_same_frame_at_any_scale_height_or_moment_constant():
    """PX4 normalises its mix: positions given in other units (an airframe's
    +-1 square), PX4's default moment constant and thrust, a rotor's height,
    and a centimetre out of place are the same frame."""
    values = px4_parameters(IRIS)
    for i in range(4):
        values[f"CA_ROTOR{i}_PX"] *= 5.0
        values[f"CA_ROTOR{i}_PY"] *= 5.0
        values[f"CA_ROTOR{i}_PZ"] = -0.3
        del values[f"CA_ROTOR{i}_CT"]  # PX4's 6.5
        if IRIS.rotors[i].spin == 1:
            del values[f"CA_ROTOR{i}_KM"]  # PX4's 0.05: counter-clockwise
    values["CA_ROTOR0_AZ"] = -1.0
    check_geometry(values, IRIS)
    values = px4_parameters(IRIS)
    values["CA_ROTOR1_PY"] += 0.01
    check_geometry(values, IRIS)


def test_a_square_is_not_the_iris():
    """PX4's airframe files often give a quadrotor X as a +-1 square: right
    for a square frame, not for the Iris (arms 0.13 forward, 0.20-0.22 out)."""
    values: dict[str, float] = {"CA_ROTOR_COUNT": 4}
    for i, (x, y) in enumerate([(1, 1), (-1, -1), (1, -1), (-1, 1)]):
        values[f"CA_ROTOR{i}_PX"], values[f"CA_ROTOR{i}_PY"] = x, y
        values[f"CA_ROTOR{i}_KM"] = 0.05 * IRIS.rotors[i].spin
    with pytest.raises(ParameterFileError, match="same frame"):
        check_geometry(values, IRIS)


def test_what_differs_without_changing_the_allocation_is_noted():
    values = px4_parameters(IRIS)
    values.pop("THR_MDL_FAC")  # riendas.sih's 0 is SIH's, not a drone's motors
    assert notes(values, IRIS) == []
    for i in range(4):
        values[f"CA_ROTOR{i}_KM"] = 0.05 * IRIS.rotors[i].spin  # PX4's default
    values["MPC_THR_HOVER"] = hover_thrust(IRIS) + 0.06
    values["CA_ROTOR2_CT"] = 6.0
    values["THR_MDL_FAC"] = 0.3
    found = " | ".join(notes(values, IRIS))
    assert "moment constants (CA_ROTORn_KM, 0.05 to 0.05)" in found
    assert "differ from rotor to rotor" in found
    assert "MPC_THR_HOVER = 0.587" in found and "give 0.527" in found
    assert "THR_MDL_FAC = 0.3 describes the drone's motors" in found
    values["MPC_THR_HOVER"] = hover_thrust(IRIS) + 0.04
    assert "MPC_THR_HOVER" not in " | ".join(notes(values, IRIS))


# ---- a drone file that names its PX4 file -----------------------------------------


def iris_with_file(tmp_path: Path, text: str, extra: dict | None = None) -> Path:
    data = yaml.safe_load((ROOT / "drones" / "iris.yaml").read_text(encoding="utf-8"))
    data["px4"] = {
        "source": "my Iris, saved from QGroundControl",
        "file": "iris.params",
    }
    data["px4"].update(extra or {})
    written(tmp_path, text, "iris.params")
    return written(tmp_path, yaml.safe_dump(data), "iris.yaml")


def test_a_drone_file_reads_its_px4_file_and_its_own_names_win(tmp_path):
    lines = "".join(
        f"1\t1\t{name}\t{float(value)!r}\t9\n"
        for name, value in px4_parameters(IRIS).items()
    )
    path = iris_with_file(tmp_path, QGC_FILE + lines, {"MC_ROLLRATE_K": 1.1})
    drone = load_drone(path)
    assert drone.px4.k[0] == 1.1  # the drone file's own
    assert drone.px4.p[2] == pytest.approx(0.3, rel=1e-7)  # the PX4 file's
    assert drone.px4.gyro_cutoff == 30.0
    assert (
        px4_file(yaml.safe_load(path.read_text()), tmp_path) == tmp_path / "iris.params"
    )


def test_a_px4_file_of_another_frame_is_refused(tmp_path):
    path = iris_with_file(
        tmp_path, QGC_FILE.replace("CA_ROTOR_COUNT\t4", "CA_ROTOR_COUNT\t6")
    )
    with pytest.raises(DroneError, match=r"iris\.yaml: px4\.file: CA_ROTOR_COUNT = 6"):
        load_drone(path)


def test_a_px4_file_that_is_not_there_or_not_on_disk(tmp_path):
    path = iris_with_file(tmp_path, QGC_FILE)
    (tmp_path / "iris.params").unlink()
    with pytest.raises(DroneError, match=r"px4\.file: no such file"):
        load_drone(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    with pytest.raises(DroneError, match="only a drone file read from disk"):
        drone_from_dict(data)
    assert px4_file({"px4": {"source": "s"}}, tmp_path) is None


# ---- SIH and PX4's rate loop from a drone -----------------------------------------


def test_riendas_sih_sets_the_drones_rate_loop():
    values = drone_parameters(IRIS_DRONE)
    assert {k: v for k, v in values.items() if k in parameters(IRIS)} == parameters(
        IRIS
    )
    assert values["MC_ROLLRATE_P"] == 0.15 and values["IMU_GYRO_CUTOFF"] == 40.0
    assert values["THR_MDL_FAC"] == 0.0  # SIH's linear thrust
    assert len(values) == 61
    data = yaml.safe_load((ROOT / "drones" / "iris.yaml").read_text(encoding="utf-8"))
    data["px4"] = {"source": "tuned", "MC_PITCHRATE_K": 1.3}
    tuned = drone_parameters(drone_from_dict(data))
    assert tuned["MC_PITCHRATE_K"] == 1.3
    np.testing.assert_equal(tuned["SIH_MASS"], IRIS.mass)
