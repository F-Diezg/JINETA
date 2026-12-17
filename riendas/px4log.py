"""PX4's rate loop as its own flight log records it: a fixture for the tests.

PX4 logs what its rate loop does (a ULog file, `fs/log/<date>/*.ulg` in SITL).
With the logger's high-rate profile and a few topics added (SITL.md), every
cycle of the loop is there: the raw gyro sample (`sensor_gyro`), the filtered
rate and angular acceleration (`vehicle_angular_velocity`), the rate setpoint
(`vehicle_rates_setpoint`), the torque and thrust setpoints, the integral
(`rate_ctrl_status`), what the allocation could not give
(`control_allocator_status`) and the motors' outputs (`actuator_motors`).
`extract` keeps the cycles of chosen windows of a flight as plain arrays, so
the tests check `jineta.jinete.px4` against PX4 stage by stage without
pyulog (needed only here: `pip install pyulog`). The logger drops a sample
now and then; a cycle missing from any of these topics is left out, and the
gyro (which the filters need without gaps) is kept whole in `gyro_all`.

The rate setpoint of a cycle: in lockstep SITL time moves in whole loop
periods, so a setpoint can carry the same moment as the cycle that may or may
not have used it (it depends on the order PX4's threads ran in). Both are
kept: `setpoint`, the newest published clearly before the cycle, and
`setpoint_same`, the newest up to the cycle's moment; PX4 used one of them.

    python -m riendas.px4log <log.ulg> <out.npz> --windows 15.8:16.6 ...
"""

import argparse

import numpy as np

# The parameters of the loop kept with the fixture, to check they are the
# ones the model is given.
PARAMETERS = (
    "MC_ROLLRATE_P",
    "MC_ROLLRATE_I",
    "MC_ROLLRATE_D",
    "MC_ROLLRATE_FF",
    "MC_ROLLRATE_K",
    "MC_PITCHRATE_P",
    "MC_PITCHRATE_I",
    "MC_PITCHRATE_D",
    "MC_PITCHRATE_FF",
    "MC_PITCHRATE_K",
    "MC_YAWRATE_P",
    "MC_YAWRATE_I",
    "MC_YAWRATE_D",
    "MC_YAWRATE_FF",
    "MC_YAWRATE_K",
    "MC_RR_INT_LIM",
    "MC_PR_INT_LIM",
    "MC_YR_INT_LIM",
    "MC_YAW_TQ_CUTOFF",
    "MC_AIRMODE",
    "MC_GC_EN",
    "MC_BAT_SCALE_EN",
    "IMU_GYRO_CUTOFF",
    "IMU_DGYRO_CUTOFF",
    "IMU_INTEG_RATE",
)

# vehicle_status.nav_state in offboard mode, and arming_state when armed.
NAV_STATE_OFFBOARD = 14
ARMING_STATE_ARMED = 2

# Publications closer than this [us] carry the same moment (lockstep).
SAME_MOMENT_US = 1000


def _topic(log, name: str) -> dict:
    matches = [d for d in log.data_list if d.name == name and d.multi_id == 0]
    if not matches:
        raise ValueError(f"the log has no {name}: see riendas/SITL.md for the topics")
    return matches[0].data


def _columns(data: dict, prefix: str, count: int) -> np.ndarray:
    return np.column_stack([data[f"{prefix}[{i}]"] for i in range(count)])


def _newest_before(times: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """Index of the newest entry of `times` strictly before each moment (-1
    if none)."""
    return np.searchsorted(times, moments, side="left") - 1


def extract(path: str, windows: list[tuple[float, float]]) -> dict[str, np.ndarray]:
    """The rate loop's cycles in the windows [start, end] (seconds from the
    first torque setpoint) of the ULog at `path`, as arrays (see the module)."""
    from pyulog import ULog  # only this script needs it

    log = ULog(path)
    torque = _topic(log, "vehicle_torque_setpoint")
    thrust = _topic(log, "vehicle_thrust_setpoint")
    velocity = _topic(log, "vehicle_angular_velocity")
    gyro = _topic(log, "sensor_gyro")
    setpoints = _topic(log, "vehicle_rates_setpoint")
    status = _topic(log, "rate_ctrl_status")
    allocator = _topic(log, "control_allocator_status")
    motors = _topic(log, "actuator_motors")
    landing = _topic(log, "vehicle_land_detected")
    vehicle = _topic(log, "vehicle_status")

    cycle = torque["timestamp_sample"].astype(np.int64)
    published = torque["timestamp"].astype(np.int64)
    origin = published[0]
    seconds = (published - origin) * 1e-6
    keep = np.zeros(len(cycle), dtype=bool)
    for start, end in windows:
        keep |= (seconds >= start) & (seconds <= end)
    # The logger drops a sample now and then: keep the cycles every topic has.
    for data in (velocity, gyro, thrust, motors):
        keep &= np.isin(cycle, data["timestamp_sample"].astype(np.int64))

    def by_sample(data: dict, key: str = "timestamp_sample") -> np.ndarray:
        """Row of `data` with each kept cycle's sample time (all must exist)."""
        times = data[key].astype(np.int64)
        rows = np.searchsorted(times, cycle[keep])
        rows = np.minimum(rows, len(times) - 1)
        if np.any(times[rows] != cycle[keep]):
            raise ValueError("a kept cycle is missing from a topic")
        return rows

    v = by_sample(velocity)
    g = by_sample(gyro)
    f = by_sample(thrust)
    m = by_sample(motors)

    # In lockstep SITL time moves in whole loop periods: a setpoint and the
    # cycle can carry the same moment. The newest setpoint clearly before the
    # cycle, and the newest up to the same moment: PX4 used one of the two.
    setpoint_times = setpoints["timestamp"].astype(np.int64)
    rates = np.column_stack([setpoints["roll"], setpoints["pitch"], setpoints["yaw"]])
    before = _newest_before(setpoint_times, published[keep] - SAME_MOMENT_US)
    same = _newest_before(setpoint_times, published[keep] + SAME_MOMENT_US)
    setpoint = rates[np.clip(before, 0, None)]
    setpoint_same = rates[np.clip(same, 0, None)]

    # The integral after the cycle: published in the cycle, just before its
    # torque.
    status_times = status["timestamp"].astype(np.int64)
    integral = np.column_stack(
        [
            status["rollspeed_integ"],
            status["pitchspeed_integ"],
            status["yawspeed_integ"],
        ]
    )
    after_cycle = np.searchsorted(status_times, published[keep], side="right") - 1

    allocator_times = allocator["timestamp"].astype(np.int64)
    a = _newest_before(allocator_times, published[keep])
    unallocated = _columns(allocator, "unallocated_torque", 3)[np.clip(a, 0, None)]
    achieved = allocator["torque_setpoint_achieved"][np.clip(a, 0, None)].astype(bool)

    land_times = landing["timestamp"].astype(np.int64)
    k = np.clip(_newest_before(land_times, published[keep]), 0, None)
    landed = (landing["landed"][k] | landing["maybe_landed"][k]).astype(bool)

    vehicle_times = vehicle["timestamp"].astype(np.int64)
    status_rows = _newest_before(vehicle_times, published[keep] + 1)
    offboard = vehicle["nav_state"][np.clip(status_rows, 0, None)] == NAV_STATE_OFFBOARD
    armed = vehicle["arming_state"][np.clip(status_rows, 0, None)] == ARMING_STATE_ARMED

    # Every gyro sample of the windows, for the filters, which need them all.
    gyro_times = gyro["timestamp_sample"].astype(np.int64)
    gyro_seconds = (gyro_times - origin) * 1e-6
    whole = np.zeros(len(gyro_times), dtype=bool)
    for start, end in windows:
        whole |= (gyro_seconds >= start) & (gyro_seconds <= end)
    gyro_all = np.column_stack([gyro["x"], gyro["y"], gyro["z"]])[whole]
    gyro_index = np.searchsorted(gyro_times[whole], cycle[keep])

    rows = np.where(keep)[0]
    previous = np.maximum(rows - 1, 0)
    return {
        "time": seconds[keep],
        "dt": (cycle[keep] - cycle[previous]) * 1e-6,
        "window": np.searchsorted(
            np.array([w[0] for w in windows]), seconds[keep], side="right"
        )
        - 1,
        "gyro": np.column_stack([gyro["x"], gyro["y"], gyro["z"]])[g],
        "gyro_all": gyro_all,
        "gyro_all_time": gyro_seconds[whole],
        "gyro_index": gyro_index,
        "rate": _columns(velocity, "xyz", 3)[v],
        "acceleration": _columns(velocity, "xyz_derivative", 3)[v],
        "setpoint": setpoint,
        "setpoint_same": setpoint_same,
        "thrust": -_columns(thrust, "xyz", 3)[f][:, 2],
        "integral": integral[after_cycle],
        "integral_before": integral[np.maximum(after_cycle - 1, 0)],
        "torque": _columns(torque, "xyz", 3)[keep],
        "previous_yaw_torque": torque["xyz[2]"][previous],
        "unallocated": unallocated,
        "achieved": achieved,
        "landed": landed,
        "offboard": offboard,
        "armed": armed,
        "motors": _columns(motors, "control", 4)[m],
        "parameter_names": np.array(PARAMETERS),
        "parameter_values": np.array([log.initial_parameters[p] for p in PARAMETERS]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("log")
    parser.add_argument("out")
    parser.add_argument(
        "--windows",
        nargs="+",
        required=True,
        help="start:end in seconds from the first torque setpoint",
    )
    args = parser.parse_args()
    windows = [tuple(float(x) for x in w.split(":")) for w in args.windows]
    arrays = extract(args.log, windows)
    compact = {
        key: value.astype(np.float32) if value.dtype == np.float64 else value
        for key, value in arrays.items()
    }
    compact["parameter_values"] = arrays["parameter_values"]
    np.savez_compressed(args.out, **compact)
    print(f"{len(arrays['time'])} cycles written to {args.out}")


if __name__ == "__main__":
    main()
