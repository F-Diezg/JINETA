"""PX4's SIH set up as a Jineta profile, and PX4 set up for a lap from riendas.

SIH (simulation-in-hardware) is PX4's own lightweight simulator: a rigid body
inside PX4 itself, with simulated IMU, magnetometer, barometer and GPS, so
PX4 runs whole (its estimator EKF2, its controllers, its checks) with no
external simulator. Its quadrotor (`src/modules/simulation/simulator_sih`,
PX4 main at commit b5f21ea) is simpler than Jineta's, and is set up from the
profile as closely as its parameters allow:

  SIH_MASS, SIH_IXX..IZZ     the profile's mass and inertia (cross terms 0)
  SIH_T_MAX                  one rotor's thrust at full speed (k_T w_max^2)
  SIH_Q_MAX                  its reaction torque then (moment constant x that)
  SIH_L_ROLL, SIH_L_PITCH    SIH has one arm for roll and one for pitch: the
                             mean |y| and |x| of the rotors (the Iris's roll
                             arms are 0.22 m in front and 0.20 m behind)
  SIH_KDV                    SIH's drag is linear in the speed: the profile's
                             rotor drag at hover (n c_rd w_hover), the main
                             drag of a slow multirotor; the body drag
                             (quadratic) is left out (~0.6 N at 8 m/s for the
                             Iris, against ~4.5 N of rotor drag)
  SIH_KDW                    0: Jineta has no angular damping
  SIH_T_TAU                  SIH's thrust follows its command with one time
                             constant: the mean of the profile's motor lag up
                             and down (Jineta's lag is on the rotor speed,
                             different up and down)

SIH's thrust is proportional to its motor command, so PX4's motor model is
linear (THR_MDL_FAC = 0) and its allocation (CA_ROTOR*: the profile's rotor
positions, spins and thrust) makes a normalised thrust t give t of every
rotor's maximum, as `jinete.px4` reads it; PX4's hover thrust
MPC_THR_HOVER is set to `thrust.hover_thrust`.

For a lap from a companion computer with no radio and no ground station:
COM_RC_IN_MODE = 4 (no manual control, so no radio checks or radio-loss
failsafe), and COM_OBL_RC_ACT = 4 (Land when the setpoints stop, as the
stand-in does).

PX4's rate loop is set as the drone's (phase 15: a drone file's `px4`,
`picadero.drone`; PX4's defaults for the Iris), but for THR_MDL_FAC, which
stays SIH's 0: what a policy trained over that loop meets in SITL is the
loop it was trained over.

`parameters(params)` gives the vehicle's, `drone_parameters(drone)` a drone
file's with its rate loop; `python -m riendas.sih --drone drones/x.yaml`
sends them to a running PX4 over MAVLink (PARAM_SET) and checks each answer;
restart PX4 if it asks (SIH reads its parameters when they change; the
allocation too).
"""

import argparse

import numpy as np

from jineta.core.environment import GRAVITY
from jineta.jinete.multirotor import MultirotorParams
from jineta.jinete.px4 import hover_thrust
from jineta.picadero.drone import Drone, load_drone

# PX4 parameters that are integers (the rest are floats).
INTEGER_PARAMETERS = frozenset(
    {"SIH_VEHICLE_TYPE", "CA_ROTOR_COUNT", "COM_RC_IN_MODE", "COM_OBL_RC_ACT"}
)


def hover_rotor_speed(params: MultirotorParams) -> float:
    """The rotor speed [rad/s] that holds the vehicle up (all rotors alike)."""
    thrust = params.mass * GRAVITY / len(params.rotors)
    return float(np.sqrt(thrust / params.thrust_coefficient))


def sih_parameters(params: MultirotorParams) -> dict[str, float]:
    """SIH's quadrotor set up as the profile (see the module)."""
    if len(params.rotors) != 4:
        raise ValueError("SIH's multirotor is a quadrotor X: four rotors")
    positions = np.array([rotor.position for rotor in params.rotors])
    t_max = params.max_rotor_thrust
    inertia = params.inertia
    return {
        "SIH_VEHICLE_TYPE": 0,  # quadrotor
        "SIH_MASS": params.mass,
        "SIH_IXX": inertia[0, 0],
        "SIH_IYY": inertia[1, 1],
        "SIH_IZZ": inertia[2, 2],
        "SIH_IXY": 0.0,
        "SIH_IXZ": 0.0,
        "SIH_IYZ": 0.0,
        "SIH_T_MAX": t_max,
        "SIH_Q_MAX": params.moment_constant * t_max,
        "SIH_L_ROLL": float(np.mean(np.abs(positions[:, 1]))),
        "SIH_L_PITCH": float(np.mean(np.abs(positions[:, 0]))),
        "SIH_KDV": len(params.rotors)
        * params.rotor_drag_coefficient
        * hover_rotor_speed(params),
        "SIH_KDW": 0.0,
        "SIH_T_TAU": 0.5
        * (params.motor_time_constant_up + params.motor_time_constant_down),
    }


def px4_parameters(params: MultirotorParams) -> dict[str, float]:
    """PX4's allocation, motor model and hover thrust for the profile, and
    what a lap from riendas needs (see the module)."""
    values: dict[str, float] = {"CA_ROTOR_COUNT": len(params.rotors)}
    for i, rotor in enumerate(params.rotors):
        x, y, z = rotor.position
        values[f"CA_ROTOR{i}_PX"] = x
        values[f"CA_ROTOR{i}_PY"] = y
        values[f"CA_ROTOR{i}_PZ"] = z
        values[f"CA_ROTOR{i}_KM"] = rotor.spin * params.moment_constant
        values[f"CA_ROTOR{i}_CT"] = params.max_rotor_thrust
    values["THR_MDL_FAC"] = 0.0
    values["MPC_THR_HOVER"] = hover_thrust(params)
    values["COM_RC_IN_MODE"] = 4
    values["COM_OBL_RC_ACT"] = 4
    return values


def parameters(params: MultirotorParams) -> dict[str, float]:
    """SIH and PX4's allocation for a vehicle (see the module)."""
    return {**sih_parameters(params), **px4_parameters(params)}


def drone_parameters(drone: Drone) -> dict[str, float]:
    """Everything `python -m riendas.sih` sets for a drone: its vehicle's
    `parameters` and its PX4 rate loop, but for THR_MDL_FAC (SIH's 0)."""
    loop = drone.px4.to_px4()
    del loop["THR_MDL_FAC"]
    return {**parameters(drone.profile.params), **loop}


def main() -> None:
    from riendas.mavlink import SITL_CONNECTION, Link, set_parameters

    parser = argparse.ArgumentParser(
        description="Set PX4 SITL's SIH, allocation and rate loop to a drone file"
    )
    parser.add_argument("--connection", default=SITL_CONNECTION)
    parser.add_argument("--drone", default="drones/iris.yaml", help="a drone file")
    args = parser.parse_args()
    values = drone_parameters(load_drone(args.drone))
    link = Link(args.connection)
    try:
        refused = set_parameters(link, values, INTEGER_PARAMETERS)
    finally:
        link.close()
    for name, value in values.items():
        mark = "  NOT SET" if name in refused else ""
        print(f"  {name:16s} {value:.6g}{mark}")
    if refused:
        print(f"{len(refused)} parameters were not confirmed by PX4")
    else:
        print(f"{len(values)} parameters set and confirmed by PX4")


if __name__ == "__main__":
    main()
