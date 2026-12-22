"""A real drone's PX4 parameters, read from a file and checked against its profile.

PX4 keeps its settings as named parameters (`MC_ROLLRATE_P`, `CA_ROTOR0_PX`,
...). A drone's are saved from QGroundControl (Vehicle Setup > Parameters >
Tools > Save to file), a text file with one parameter a line, tab-separated:

    # Onboard parameters for Vehicle 1
    # Vehicle-Id Component-Id Name Value Type
    1	1	MC_ROLLRATE_P	0.150000005960464478	9

(QGroundControl's `ParameterManager::writeParametersToStream`; the type is
MAVLink's: 9 a float, 6 an integer). PX4's own airframe files, which set a
vehicle's defaults in its source (`ROMFS/.../airframes/4001_gz_x500`), say the
same with `param set-default MC_ROLLRATE_P 0.15` (or `param set`); both are
read (`read_parameters`).

From them:
  - `rate_loop` takes the parameters of PX4's rate loop (`jinete.px4`) and
    refuses a file whose loop does something Jineta's model of it does not
    (airmode, battery scaling, gain compression, notch filters: loose end 61):
    a policy trained over the model would fly another loop;
  - `check_geometry` compares PX4's control allocation (`CA_*`: how many
    rotors, where, which way they spin) with the profile's rotors: PX4 mixes
    its commands with its own geometry, Jineta's model of PX4 with the
    profile's (`jinete.px4.effectiveness`), so they must be the same frame
    (up to a scale: PX4 normalises its mix);
  - `notes` says what differs but does not change the allocation (PX4
    normalises it: a moment constant or a thrust that is the same for every
    rotor cancels out) or what PX4 only starts from (its hover thrust,
    MPC_THR_HOVER, which it learns in flight).

THR_MDL_FAC (PX4's motor model) is not taken: Jineta's rotors are that model
inverted exactly (see `picadero.drone`). IMU_INTEG_RATE (the loop's rate) is
not taken either: the environment runs the loop at its own 100 Hz, which moves
its response by less than a millisecond from 250 Hz (phase 14b).
"""

from pathlib import Path

import numpy as np

from jineta.core.strict import FileError
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.px4 import (
    ROTOR_AXIS,
    PX4RateParams,
    effectiveness,
    hover_thrust,
    normalized_mix,
    px4_parameter_names,
)


class ParameterFileError(FileError):
    """A PX4 parameter file that cannot be used; the message says why."""


# Features of PX4's rate loop that the model leaves out (jinete.px4), with the
# value that switches each off (PX4's default for a multirotor).
NOT_MODELLED = {
    "MC_AIRMODE": 0.0,  # airmode: the thrust raised to keep authority
    "MC_BAT_SCALE_EN": 0.0,  # the torque scaled with the battery's voltage
    "MC_GC_EN": 0.0,  # gain compression
    "IMU_GYRO_NF0_FRQ": 0.0,  # the gyro's static notch filters
    "IMU_GYRO_NF1_FRQ": 0.0,
    "IMU_GYRO_DNF_EN": 0.0,  # the gyro's dynamic notch filters
}

# PX4's names the model takes from a file (THR_MDL_FAC left out: see above).
RATE_LOOP_NAMES = [name for name in px4_parameter_names() if name != "THR_MDL_FAC"]

# How far PX4's normalised mix may be from the profile's: on the Iris, a
# rotor 2 cm out of place (0.045); a frame measured to the centimetre passes.
MIX_TOLERANCE = 0.05

# PX4's defaults of a rotor's moment constant and thrust (CA_ROTORn_KM, _CT).
CA_DEFAULTS = {"KM": 0.05, "CT": 6.5}

# A hover thrust this far from PX4's (as a fraction of full thrust) is noted.
HOVER_TOLERANCE = 0.05


def read_parameters(path: str | Path) -> dict[str, float]:
    """The parameters of a QGroundControl parameter file or a PX4 airframe
    file (see the module), by name. A line that is neither (a comment, an
    empty line, a shell command) is left out; a name given twice keeps its
    last value, as PX4 would."""
    path = Path(path)
    values: dict[str, float] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        words = stripped.split()
        if words[:2] in (["param", "set-default"], ["param", "set"]):
            if len(words) < 4:
                raise ParameterFileError(f"{path}:{number}: '{stripped}'")
            name, text = words[2], words[3]
        elif "\t" in line:
            fields = line.split("\t")
            if len(fields) != 5:
                raise ParameterFileError(
                    f"{path}:{number}: expected vehicle, component, name, value "
                    f"and type separated by tabs: '{stripped}'"
                )
            name, text = fields[2].strip(), fields[3].strip()
        else:
            continue
        try:
            values[name] = float(text)
        except ValueError:
            raise ParameterFileError(
                f"{path}:{number}: {name} is not a number: '{text}'"
            ) from None
    if not values:
        raise ParameterFileError(f"{path}: no PX4 parameters in it")
    return values


def rate_loop(values: dict[str, float]) -> PX4RateParams:
    """PX4's rate loop as the parameters set it (a name not there keeps
    PX4's default); refused when it uses a feature the model leaves out."""
    for name, off in NOT_MODELLED.items():
        if name in values and values[name] != off:
            raise ParameterFileError(
                f"{name} = {values[name]:g}: Jineta's model of PX4's rate loop "
                f"leaves this out (it must be {off:g}); a policy trained over "
                "the model would fly another loop: set it off on the drone"
            )
    return PX4RateParams.from_px4(
        {name: values[name] for name in RATE_LOOP_NAMES if name in values}
    )


def px4_mix(values: dict[str, float], count: int) -> np.ndarray:
    """PX4's normalised mix (n, 6) built from its CA_ROTOR parameters, as PX4
    builds it (`jinete.px4.effectiveness` and `normalized_mix`, with PX4's
    numbers instead of the profile's). A rotor's position must be there; its
    moment constant and thrust left out are PX4's defaults (`CA_DEFAULTS`)."""
    columns = []
    for i in range(count):
        position = np.zeros(3)
        for k, axis in enumerate("XYZ"):
            name = f"CA_ROTOR{i}_P{axis}"
            if name in values:
                position[k] = values[name]
            elif axis != "Z":
                raise ParameterFileError(f"{name}: missing (rotor {i}'s position)")
        km = values.get(f"CA_ROTOR{i}_KM", CA_DEFAULTS["KM"])
        ct = values.get(f"CA_ROTOR{i}_CT", CA_DEFAULTS["CT"])
        moment = ct * np.cross(position, ROTOR_AXIS) - ct * km * ROTOR_AXIS
        columns.append(np.concatenate([moment, ct * ROTOR_AXIS]))
    return normalized_mix(np.array(columns).T)


def check_geometry(values: dict[str, float], params: MultirotorParams) -> None:
    """PX4's control allocation must be the profile's frame: as many rotors,
    spinning the same way, pointing up, and mixing roll, pitch and yaw as the
    profile's rotors do (PX4's normalised mix within `MIX_TOLERANCE` of the
    profile's: PX4 scales positions, moment constants and thrusts out, so a
    square given as +-1, as PX4's airframe files often do, is the same square
    in metres; the height of a rotor does not change its moments). A file
    without CA_ROTOR parameters is not checked. ParameterFileError
    otherwise."""
    if not any(name.startswith("CA_ROTOR") for name in values):
        return
    rotors = params.rotors
    count = int(values.get("CA_ROTOR_COUNT", len(rotors)))
    if count != len(rotors):
        raise ParameterFileError(
            f"CA_ROTOR_COUNT = {count}: the profile has {len(rotors)} rotors"
        )
    for i, rotor in enumerate(rotors):
        name = f"CA_ROTOR{i}_KM"
        km = values.get(name, CA_DEFAULTS["KM"])
        if km != 0.0 and (1 if km > 0.0 else -1) != rotor.spin:
            turns = "ccw" if rotor.spin == 1 else "cw"
            raise ParameterFileError(
                f"{name} = {km:g}: rotor {i} of the profile turns {turns} (PX4: "
                "KM > 0 for a counter-clockwise rotor; 0.05 when not set)"
            )
        axis_names = [f"CA_ROTOR{i}_A{a}" for a in "XYZ"]
        if any(name in values for name in axis_names):
            pointing = zip(axis_names, (0.0, 0.0, -1.0), strict=True)
            axis = [values.get(name, default) for name, default in pointing]
            if not np.allclose(axis, [0.0, 0.0, -1.0], atol=1e-6):
                raise ParameterFileError(
                    f"CA_ROTOR{i}_AX/AY/AZ = {axis}: Jineta's rotors push along "
                    "the body's -z axis (a tilted rotor is not modelled)"
                )
    theirs = px4_mix(values, count)
    mine = normalized_mix(effectiveness(params))
    gaps = np.abs(theirs - mine)[:, :3]
    if np.max(gaps) > MIX_TOLERANCE:
        # Symmetric rotors can tie up to linear algebra roundoff. Pick the
        # first for a stable diagnostic across BLAS implementations. The
        # rejection above always uses the unrounded maximum.
        largest = np.isclose(gaps, np.max(gaps), rtol=0, atol=1e-12)
        i, k = np.unravel_index(np.argmax(largest), gaps.shape)
        axis = ("roll", "pitch", "yaw")[k]
        raise ParameterFileError(
            f"PX4's allocation (CA_ROTORn_PX/PY/KM) mixes {axis} for rotor {i} "
            f"as {theirs[i, k]:.3f}, the profile's rotors as {mine[i, k]:.3f}: "
            "PX4 and the profile must describe the same frame, in the same "
            "motor order"
        )


def notes(values: dict[str, float], params: MultirotorParams) -> list[str]:
    """What differs between PX4's parameters and the profile without
    changing what PX4 does with a policy's commands (see the module)."""
    found = []
    km = [values.get(f"CA_ROTOR{i}_KM") for i in range(len(params.rotors))]
    known = [abs(k) for k in km if k is not None]
    if known and not np.allclose(known, params.moment_constant, rtol=0.1):
        found.append(
            f"PX4's moment constants (CA_ROTORn_KM, {min(known):g} to "
            f"{max(known):g}) are not the profile's {params.moment_constant:g}: "
            "PX4 normalises its yaw mix, so a constant the same for every rotor "
            "does not change it; the profile's is the one the physics flies"
        )
    ct = [values.get(f"CA_ROTOR{i}_CT") for i in range(len(params.rotors))]
    known = [c for c in ct if c is not None]
    if known and not np.allclose(known, known[0], rtol=1e-6):
        found.append(
            f"PX4's rotor thrusts (CA_ROTORn_CT) differ from rotor to rotor "
            f"({min(known):g} to {max(known):g}); the profile's rotors are alike"
        )
    if "MPC_THR_HOVER" in values:
        mine = hover_thrust(params)
        if abs(values["MPC_THR_HOVER"] - mine) > HOVER_TOLERANCE:
            found.append(
                f"PX4's hover thrust MPC_THR_HOVER = {values['MPC_THR_HOVER']:g}, "
                f"the profile's numbers give {mine:.3f}: one of them is off (PX4 "
                "learns its own in flight, MPC_USE_HTE; a flight log's hover "
                "thrust estimate says which)"
            )
    if "THR_MDL_FAC" in values and values["THR_MDL_FAC"] != 1.0:
        found.append(
            f"THR_MDL_FAC = {values['THR_MDL_FAC']:g} describes the drone's "
            "motors; Jineta's rotors are PX4's motor model inverted exactly "
            "(the profile's thrust coefficient stands for the motors)"
        )
    return found
