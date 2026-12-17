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
   It sets SIH's drone and PX4's allocation to the Iris and confirms the 40
   parameters; PX4 keeps them. Stop PX4 and start it again (step 1), so SIH
   starts with them.
3. Windows: `python -m riendas --align`, with `--agent <file.npz>` for another
   policy. `--align` puts PX4's frame (it starts where PX4 booted, x to the
   north) on the course's at the start of the lap. The lap is recorded:
   `python -m tribuna runs/riendas/<folder>`.

PX4 sends to UDP 14540 on its own computer; with mirrored networking that is
Windows' too. Without it, run `python -m riendas` inside Ubuntu instead (the
repository cloned there, its own `.venv`).
