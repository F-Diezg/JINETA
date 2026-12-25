# Flying a policy through PX4 in software-in-the-loop (SITL)

PX4 runs on Linux; on Windows 11 it runs inside WSL2 (a Linux that Windows
runs alongside itself). Jineta stays on Windows: `python -m riendas` talks to
PX4 over UDP on this computer. PX4 simulates the drone with SIH, its own
lightweight simulator (no Gazebo, no graphics), set up as the Iris.

Checked in Claude's workspace (Linux) with PX4 main at commit b5f21ea:
`make px4_sitl_sih`, `python -m riendas.sih`, `python -m riendas --align`.
The Windows and WSL2 parts are the author's to check.

## Once: WSL2, PX4 and its tools

1. In PowerShell **as administrator**: `wsl --install -d Ubuntu-24.04`, restart
   Windows when it asks, open "Ubuntu" from the Start menu and choose a Linux
   user name and password.
2. Share `localhost` between Windows and WSL2 ("mirrored" networking, Windows
   11 22H2 or later): create the file `C:\Users\<you>\.wslconfig` with

   ```
   [wsl2]
   networkingMode=mirrored
   ```

   then, in PowerShell, `wsl --shutdown` (WSL starts again with it).
3. In the Ubuntu window:

   ```
   sudo apt update && sudo apt install -y git
   git clone https://github.com/PX4/PX4-Autopilot.git --recursive
   bash ./PX4-Autopilot/Tools/setup/ubuntu.sh --no-nuttx --no-sim-tools
   ```

   (`--no-nuttx`: no compiler for flight controllers; `--no-sim-tools`: no
   Gazebo. Several GB and a while.) Close Ubuntu and, in PowerShell,
   `wsl --shutdown` once more.
4. In Ubuntu: `cd PX4-Autopilot && make px4_sitl_sih sihsim_quadx`. The first
   build takes a while; it ends in PX4's console (`pxh>`), with
   "Ready for takeoff!".

## Every time

1. Ubuntu: `cd PX4-Autopilot && make px4_sitl_sih sihsim_quadx` (Ctrl+C or
   `shutdown` in `pxh>` stops it).
2. Windows, in the repository, the first time only: `python -m riendas.sih`.
   It sets SIH's drone, PX4's allocation and PX4's rate loop to the Iris
   (`drones/iris.yaml`; another drone: `--drone drones/<file>.yaml`) and
   confirms the 61 parameters; PX4 keeps them. Stop PX4 and start it again
   (step 1), so SIH starts with them. (Type `param save` in `pxh>` before
   stopping it: stopped too soon, PX4 forgets them and flies its own 1 kg drone.)
3. Windows: `python -m riendas --align`, with `--agent <file.npz>` for another
   policy. `--align` puts PX4's frame (it starts where PX4 booted, x to the
   north) on the course's at the start of the lap. The lap is recorded:
   `python -m tribuna runs/riendas/<folder>`.
4. A policy that flies by its drone's thrust (phase 20) needs its hover thrust
   first: `python -m riendas --align --agent <file.npz> --hover`, which says the
   number and the command for the lap; restart PX4 between the two, so the drone
   is back on its start. A heavier drone: `param set SIH_MASS 2.45`, `param save`
   in `pxh>`, and PX4 started again (the X500's own is 2.0643 kg).

PX4 sends to UDP 14540 on its own computer; with mirrored networking that is
Windows' too. Without it, run `python -m riendas` inside Ubuntu instead (the
repository cloned there, its own `.venv`).

## PX4's own log of its rate loop (phase 14b)

`tests/data/px4_sitl_rate_loop.npz`, which checks `jineta.jinete.px4` against
PX4, was written from PX4's flight log of a flight in SITL (Claude's
workspace, PX4 main at b5f21ea). To write another one:

1. Before starting PX4, in its folder
   `build/px4_sitl_sih/rootfs/fs/etc/logging/`, a file `logger_topics.txt`
   with the topics PX4 does not log at full rate by default:

   ```
   sensor_gyro 0
   control_allocator_status 0
   vehicle_land_detected 0
   vehicle_control_mode 0
   rate_ctrl_status 0
   ```

2. In PX4's console (`pxh>`): `param set SDLOG_PROFILE 147` (its default 131
   plus the high-rate topics), `param save`; stop PX4 and start it again.
3. Fly (`python -m riendas.steps`, `python -m riendas --align`). Each flight
   is logged in `build/px4_sitl_sih/rootfs/fs/log/<date>/<time>.ulg`.
4. `pip install pyulog`, then `python -m riendas.px4log <log.ulg> <out.npz>
   --windows 15.8:16.6 28.3:31.0` (seconds from the log's first torque
   setpoint; pick the windows flown in offboard mode).

In SITL with SIH the loop runs at 250 Hz (`IMU_INTEG_RATE` 250, set by PX4's
`px4-rc.simulator`); on a flight controller it runs at the gyro's rate
(`IMU_GYRO_RATEMAX`, 800 Hz for a multirotor).
