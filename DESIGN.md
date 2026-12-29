# Jineta — Design Document

> Living document. Update it at the end of each phase. It lives in the repo and in
> the claude.ai Project "Jineta", so every new chat there starts with full context.
> Section 8 records the author's workflow with Claude and Codex.

## 1. What Jineta is

A **realistic simulator to train drones for indoor flight**: a 6-DOF physics engine,
indoor environments (rooms, gates, obstacles) and a training loop in which a drone
learns a task with artificial intelligence (reinforcement learning), so that what it
learns can later be flown by the real vehicle.

**MVP:** a quadrotor (the Iris profile) learns to fly an **indoor obstacle course in
the shortest possible time**: take off from a start point, cross a sequence of gates
in order without touching a wall, an obstacle or the floor, and finish at the last
gate. The time is measured against a classical baseline (a hand-written controller
on the same course), so "the AI flies it well" is a number, not an impression. The
policy is designed from the start to be deployable: its output is what a real
PX4 autopilot accepts from a companion computer (collective thrust and body rates,
see section 6), not a command only the simulator understands.

**Final goal:** any user builds the environment and the drone profile they need for
their purpose (a course, a warehouse, an inspection route; a racing quadrotor, a
heavier camera drone) and trains a drone for it, with the confidence that the
simulated vehicle behaves like the real one.

**Where it stands (end of phase 22b):** the physics engine is built and validated
(phases 1–6c): integrators, rigid body, atmosphere and wind, a quadrotor with its
cascaded autopilot, a fixed-wing aircraft with its own autopilot, and a Kalman
filter. The indoor world is built (phase 8): rooms with obstacles and gates read
from course files, take-off from the floor, collisions with a 13-sphere hitbox,
a referee that times a lap. The batch engine (phase 9) flies many drones at
once, equal to the reference engine to rounding. The training environment
(phase 10) commands collective thrust and body rates at 50 Hz, as PX4 accepts
them from a companion computer, and the classical baseline flies the first
course in 6.77 s. **The MVP works (phase 11):** PPO, written in NumPy in the
project, taught the Iris to fly the first course in **3.23 s**, half the
baseline's time with the same thrust and rate limits, never closer than 13 cm to
anything; the reference engine replays the lap exactly. Random courses with
gates and obstacles, a policy that sees the nearest surfaces, and training on
many courses at once are built; a pilot for any course needs a longer training
than one session here (loose end 40). **Realism (phase 12):** the motors lag
behind their commands, the floor pushes the rotors up (ground effect), the
policy sees what the drone estimates from simulated motion capture and IMU, its
commands arrive late, and every episode can draw a different drone (mass,
inertia, thrust, drag, motor lag, latency); a lap counts only if the drone
stops under control after it. Training uses every core. Measured: the phase 11
policy is fragile (20 ms of latency with the motor lag crash it; 10 % of drawn
drones finish), and the policies that cope with all of it still have to be
trained on the author's computer (loose end 45). **A policy can be watched
learning (phase 13):** every training keeps its evaluations' laps with the
agent that flew them, and `tribuna`, a viewer outside the engine, plays them in
3D (a web page drawn with three.js, in a window of its own), live while the
training goes on or afterwards: the course, the drones with their attitude and
their shadows, the earlier laps as fading trails coloured by how they ended,
and the training's numbers beside them. **Towards the real drone (phase
14):** with no drone yet, a trained policy is flown through the interface PX4
takes from a companion computer (`riendas`): its estimate over MAVLink in,
collective thrust (normalised as PX4's allocation means it) and body rates
out, offboard mode, the lap judged by Jineta's referee on the estimate,
safety and the end of a lap. It is tested against a stand-in of PX4 made of
Jineta and was flown against PX4 itself in software-in-the-loop (SIH set up
as the Iris), built in Claude's workspace: the whole chain works, and phase
11's policy does not fly the course through PX4, whose rate loop is slower
than the one it was trained on. **PX4's rate loop in training (phase 14b):**
PX4's own rate loop (its gyro filters, its PID with the yaw filter, its
allocation with its desaturation, read in its source) is part of Jineta,
checked cycle by cycle against PX4's own flight log in SITL; measured from
inside, it rises in about twice the time of Jineta's (129-134 ms against
64-67 ms). A policy is trained over it (`RANDOMISED_PX4_LAB`), with narrower
ranges that a real drone can be held to by the rules of its flights. The
first one (`policies/px4_course.npz`, trained in Claude's workspace) flies
31 % of the drawn drones, and flown through PX4 itself in SITL it crosses
three of the four gates on Jineta's schedule and touches the last, where
phase 11's crossed none. **The builder (phase 15):** a drone is a file
(`drones/*.yaml`) anyone can write: its numbers, landing gear and hitbox,
the parameters of its PX4's rate loop by PX4's names (or its own
QGroundControl parameter file, checked against its rotors) and the ranges
its numbers are drawn from, every section with its source. The Holybro
X500, PX4's reference quadrotor, is the first drone written only as a file.
Course files are checked for their gates' frames and ways, and a drone for
fitting the course; every agent keeps the world it was trained in (course,
drone, realism), so the examples, `riendas` and the stand-in fly it in it;
`python -m taller` checks and starts files, and `python -m tribuna
<course>` shows a course and a drone before anything flies them.
**The X500 learns from a teacher (phase 15b):** started from the Iris's
policy, the X500 did not learn its randomised lab (five trainings, at most
0.4 % of its drawn drones): the Iris's policy leans 35-48 degrees at the
take-off, which the weaker half of the drawn X500s cannot do without
sinking, and a policy cannot tell which drone it flies. A policy that
first imitates the classical path follower slowed down to 3 m/s (one
minute) flies all 256 drawn drones it never saw, in 8.65 s, as its teacher
does; making it faster than its teacher, and teaching it the stop, is
still to do (loose ends 70-71). A faster teacher written by hand for the
X500 on the first course (a timed spline, 5.8 s) showed the way, but a
program for any drone and any course cannot need hand tuning. **The
automatic teacher (phase 16):** from a drone file and a course file alone,
nothing tuned by hand, a smooth path through the gates' centres clear of
everything by the drone's reach (repaired by itself, or refused by name),
timed for the weakest drone the file's ranges draw (its thrust, tilt, drag
and how fast it can tilt), flown with the drone's own loops and PX4's
position gains, coming to rest after the finish; a policy imitates it and
PPO refines it (`train_realism --teacher`). The X500 on the first course:
97.3 % of 256 drawn drones it never saw in 6.79 s (8.65 s with the slow
teacher of phase 15b; 92.2 % in 6.74 s that also stop). On 10 random
courses it was not designed on, with the stop, the teacher finishes 95 % of
the drawn drones or more on 8 of 11 courses with the X500 and 5 of 11 with
the Iris (93-96 % on average), its copy on 3 of 11 each (82-90 %); the
hand-timed X500 teacher of the other assistant (5.8 s) remains faster.
Measured on the author's computer: 21 courses, the teacher 95 % or more on
16 with the X500 and 8 with the Iris; trained for 2.95 M steps, the X500's
policy on the first course flies 98.8 % of 256 drawn drones it never saw,
finishing and stopping, in 6.83 s. **The product (phase 17):** `python -m
taller train <course> <drone>` goes from the two files to a policy in one
command (checked, planned, taught, refined, measured on 256 drawn drones,
64 of them recorded), the viewer draws the teacher's path and tells a lap
that crossed the finish and crashed stopping from any other crash, the
survey flies its courses in parallel and keeps their laps, and the viewer
films (`tribuna.film`): a 68 s demo (`docs/demo/`) of the X500 and the Iris
with the policies of the author's runs, kept in `policies/`. PPO still
makes the teacher's copy safer, not faster (loose end 76: a policy cannot
tell which drone it flies). **The viewer (phase 18)** now draws the X500
and Iris from their Gazebo models. The new page plays recordings and
previews courses at separate addresses in one Mantine AppShell. The demo
was filmed again. **Jineta is a Windows program (phase 19):** `Jineta.exe`
opens one window to write or choose a course and a drone, check them, see
them in 3D, train a policy, watch it, compare it with its teacher and export
it. A Quick training (737 280 steps) takes 3 min 37 s on the author's
computer. **Each drone at its own pace (phase 20):** the policy is told its
drone's hover thrust and the teacher times the lap for each drawn drone. On
the author's computer, the X500 on the first course: 99.4 % of 1024 drawn
drones finish and stop in 6.12 s on average and 5.61 s in the strongest third
(99.2 % in 6.81 and 6.57 s before); on six courses, 96.0 % in 6.39 s (94.3 %
in 6.83 s). `riendas` measures the number in a hover before the lap, and that
policy finishes the whole course through PX4 (SITL), 9 of 9. **Courses are
built as in a game (phase 21):** the app's Course screen has a palette of gates
and obstacles to put in a 3D room with the mouse; the simulator marks what is
wrong after every change and draws the teacher's path, and Fly shows 16 drawn
drones on the course before a training is spent on it. **Drones are built from
parts (phase 22):** in the Hangar screen a frame, a motor with its propeller, a
battery and a load make a quadrotor, its weight, thrust and hover follow every
change, and what is saved is a drone file like any other, with PX4 gains designed
for it. Five sizes to start from, 5 to 15 inches: a Quick training of each on the
first course finishes and stops 256, 256, 244, 256 and 254 of 256 drawn drones, in
5.0 to 6.8 s, with nothing tuned by hand. **They look like what they are (phase
22b):** the frames cut as their makers cut them, motors with their windings, blades
with their pitch, woven carbon, all of it worked out by code from the catalogue's
sizes and drawn the same in every screen; no number of a drone changed. Next, as
agreed with the author: a short phase for the loose ends (22c) and a library of real
drones (23); the first real drone (24) waits until he has one.

Name: *Jineta* is a working name until the project has its own.

Author: 3rd-year aerospace engineering student. First large software project, so
code should be clear and every concept explained before it is used.

## 2. Environment

- OS: Windows (two machines: laptop + desktop, synced via GitHub)
- Python **3.13** in a `.venv` virtual environment
- The author's computer has 8 physical cores, 16 logical ones (two threads
  per core): `os.cpu_count()` counts the logical ones, so `taller train`
  uses at most four by default: more were not faster (loose end 81). A
  training spreads its environment over several with `--workers` (phase 12, `picadero.parallel`); start it after
  `$env:OPENBLAS_NUM_THREADS = 1` (otherwise NumPy's threads compete for the
  cores). Several trainings can also run at once, one per PowerShell window.
- Desktop development uses `python -m estribo`. Build the Windows ZIP
  on Windows with `requirements-build.txt` and `python -m tools.build_windows`.
  See `docs/WINDOWS.md` for the acceptance checks. The browser benchmark
  needs Playwright and Edge or Chrome. Use `python -m tools.benchmark_windows`.
- Editor: VS Code (extensions: Python, Pylance, Ruff, GitLens)
- Dependencies: `numpy`, `scipy`, `pyyaml`, `matplotlib`, `pytest`, `pytest-xdist`,
  `ruff`, `gymnasium` (1.4.0, phase 11; only the adapter and its tests use
  it, and those tests are skipped without it) and `pywebview` (the viewer's
  window, phase 13; it uses the system's web engine, WebView2 on Windows;
  without it the viewer opens in the web browser) and `pymavlink` (2.4.49,
  phase 14: MAVLink to PX4; only `riendas.mavlink` and its tests use it, and
  those tests are skipped without it), pinned in `requirements.txt`. The
  viewer's page (phase 18) is compiled from `tribuna/app/` (React,
  react-three-fiber and drei over three.js 0.187, Mantine, Recharts, Tabler
  icons) into `tribuna/web/`, which lives in the repository with the
  licences of every package bundled in (`tribuna/web/LICENSES.txt`): running
  Jineta needs no Node.js and no internet. Changing the page needs Node.js
  LTS (22.12 or newer) and, once per computer and whenever
  `package-lock.json` changes, `npm ci` in `tribuna/app` (it brings
  `node_modules/`, ignored by Git); after a change, `npm run build` there,
  or pytest fails (`tests/test_tribuna_app.py`). The page's playback tests
  (`tests/web/`, run by `tests/test_tribuna_web.py`) need Node.js, and
  their three.js test needs the page's packages (skipped without them).
  The drones' 3D models (`tribuna/models/`)
  are made by `python -m tools.drone_models`, which needs `pip install
  trimesh pycollada fast-simplification` and clones of PX4's model
  repositories (its docstring); only to make them again.
  After pulling on the other computer, run `pip install -r requirements.txt`
  when `requirements.txt` changed: `git pull` brings the list, not the packages.
  The learning algorithm is the project's own (`jineta/doma`, NumPy): no PyTorch.
- Training outputs (`runs/`) are ignored by Git; a trained policy kept in the
  repository lives in `policies/` (a .npz of ~120 kB).
- Run tests from repo root: `pytest -n auto` (pytest-xdist spreads the tests over
  every core) or `pytest -v` (one by one, every name listed); one file:
  `pytest tests\test_trim.py`; by name: `pytest -k orbit`; the last failures:
  `pytest --lf`.
- `pyproject.toml` configures pytest (`testpaths`) and ruff (line length 88, rules
  E, F, I, UP, B, RUF). VS Code's Ruff extension reads it, so the editor shows the
  same warnings as `ruff check .`
- PX4 software-in-the-loop (phase 14) runs in WSL2 (Ubuntu inside Windows
  11, mirrored networking): `riendas/SITL.md` says how; `python -m riendas`
  reaches it from Windows on UDP 14540. `riendas/px4log.py` (phase 14b)
  reads PX4's flight logs with pyulog, which is not in `requirements.txt`
  (only that script needs it: `pip install pyulog`).
- Run examples from repo root: `python -m examples.<name>`; the viewer:
  `python -m tribuna <run folder>` (phase 13), in another window while a
  training runs (`--browser`: in the web browser instead of a window); a
  policy flown through PX4 over MAVLink: `python -m riendas` (phase 14), with
  PX4 SITL or the stand-in `python -m riendas.standin` running in another
  window; the builder (phase 15): `python -m taller check <course and drone
  files>`, `python -m taller new course|drone <file>`, and `python -m tribuna
  <course.yaml> --drone <drone.yaml>` to see them.
- Save all open files (Ctrl+S) before running tests: pytest runs what is on disk.
- Before every commit run `ruff format .` (not only `--check`): it adds the final
  newline and fixes blank lines that are easy to lose when pasting code. In VS
  Code, "Files: Insert Final Newline" and format-on-save with the Ruff formatter
  do the same automatically.
- The full test run uses `pytest -n auto` on the author's computer and
  `python -m pytest -n 2` on the two cores here. Phase 22b has 1721 tests.
  Install Gymnasium, pymavlink, Node.js, the page's packages and Playwright
  with Chrome or Chromium on the PATH to run all of them. The viewer's
  browser tests include 64 models drawn in software here. Wait for the
  frame the test asks for, since the time to draw it varies by computer.
- Filming the viewer (phase 17, `tribuna.film`, `python -m examples.demo`)
  needs Playwright (`pip install playwright`, not in `requirements.txt`),
  Chrome or Edge (its "chrome" channel by default, `--browser` an executable)
  and ffmpeg on the PATH; nothing else does.
- `scipy` is used for the trim (`scipy.optimize.root`) and in the Kalman tests
  (`scipy.stats.chi2`).
- Regenerate dependencies with `pip freeze | Set-Content -Encoding ascii
  requirements.txt`. PowerShell's `>` writes UTF-16, and `Out-File -Encoding utf8`
  in Windows PowerShell 5 adds a BOM (an invisible mark at the start of the file;
  pip tolerates it, but it does not belong there). Package names are ASCII.
- A block of commands pasted into PowerShell does not stop when one line fails:
  the next lines still run. So the checks come first, and the commit only once
  they passed.
- After changing code on purpose to see a test fail, delete the `__pycache__`
  folders (`Get-ChildItem -Recurse -Directory __pycache__ | Remove-Item -Recurse`):
  Python reuses its compiled copy when the file has the same size and the same
  time to the second.
- `git rm` removes tracked files but leaves the folders that only held Python's
  `__pycache__` (untracked); remove those by hand, or a deleted package keeps
  appearing in the file explorer.

## 3. Conventions

- **Code in English** (names, comments, docstrings). Module names are themed.
- **Units: SI everywhere** (m, s, kg, rad, N). Degrees only at input/output edges.
- **Reference frame: NED** (North-East-Down): x North, y East, z Down. z points
  DOWN → altitude = −z, gravity is +g along z. Indoors "North" is just the x axis
  of the building (the room's own reference), not geographic north.
- **State vectors are NumPy arrays.**
  - Point mass: `[x, y, z, vx, vy, vz]`
  - Rotation only: `[qw, qx, qy, qz, p, q, r]`
  - Rigid body: `[x, y, z, vx, vy, vz, qw, qx, qy, qz, p, q, r]` (13 elements) —
    position and velocity in NED, quaternion BODY → NED, angular rate in body axes.
- **Quaternions:** `[w, x, y, z]` (scalar first), Hamilton product, unit norm.
  `q` rotates vectors BODY → NED: `v_ned = to_matrix(q) @ v_body`.
- **Body axes:** x forward (nose), y right, z down. Angular velocity
  `omega = [p, q, r]` is expressed in body axes: p = roll rate (about x), q = pitch
  rate (about y), r = yaw rate (about z). With a diagonal inertia tensor the body
  axes are the principal axes, and "axis 1, 2, 3" means x, y, z. These are FRD axes
  (forward-right-down). Sources in FLU (Gazebo, ROS: x forward, y left, z up) are
  converted with `jinete.profiles.flu_to_frd` (flip y and z).
- **Reference point:** the body's position is its centre of mass, and the inertia
  tensor is expressed about the centre of mass in body axes.
- Euler angles (roll φ, pitch θ, yaw ψ, ZYX order) only for display, input and the
  controllers' angle errors — never as internal state (gimbal lock at θ = ±90°):
  `quaternion.from_euler(roll, pitch, yaw)` and `quaternion.to_euler(q)`.
- **Environment models are callables** (plain functions or dataclasses with
  `__call__`), so any of them can be swapped or combined:
  - density: `altitude [m] -> rho [kg/m³]` (`DensityModel`)
  - wind: `(t [s], position NED [m]) -> wind velocity NED [m/s]` (`WindModel`)
  - these aliases, `GRAVITY` and the neutral defaults live in
    `core/environment.py`. `core` never imports `campo`; `campo` and `jinete` may
    import `core`.
  - models that only depend on height read the altitude as `-position[2]`.
- **Wind vector convention:** the NED wind vector points where the air goes TO.
  Weather reports give where it comes FROM, clockwise from north;
  `meteorological_wind(speed, direction_from_deg)` converts. An updraft has a
  negative down component. Indoors the default is still air (`no_wind`).
- **Airspeed** is the velocity relative to the air, `v − wind`. Aerodynamic forces
  use airspeed; the state keeps the ground velocity. In body axes:
  `jinete.aero.body_airspeed(t, state, wind) = R(q)ᵀ (v − wind)`, components u
  (nose), v (right), w (down); w > 0 means positive angle of attack.
- **Vehicle profiles are data, not code.** Each vehicle is a frozen (immutable)
  parameter dataclass (e.g. `MultirotorParams`), one constant per vehicle in
  `jinete/profiles.py`, with a comment citing where every number comes from. Models
  never know which vehicle they fly. The controller gains live next to the
  physical parameters of each profile, not inside them. Files that describe a
  flight name a profile (`MULTIROTOR_PROFILES`, `FIXED_WING_PROFILES`); the
  numbers stay in code next to their sources. A drone anyone writes is a
  drone file (phase 15, below); the Iris stays in code and `drones/iris.yaml`
  is the same drone, tied to it by a test.
- **Vehicle interface:** a vehicle contains a `RigidBody` and hands it its own
  `force_moment` (vehicles do not subclass `RigidBody`). It exposes
  `derivative(t, state)` and is commanded through attributes that a controller sets
  in `pre_step` (multirotor: `rotor_speed_command`, one value per rotor [rad/s]).
- **Rotor spin:** `+1` = counter-clockwise seen from above (PX4/Gazebo "ccw"); the
  body reacts the other way, so a `+1` rotor yaws the body right (positive r).
- **Collisions:** a vehicle's collision shape is its `Hitbox` (spheres in body
  axes, profile data like the rotors); walls, ceiling and obstacles are checked
  with it, the floor with the landing gear (a crash once the vehicle has left the
  floor, every gear point more than `TAKEOFF_CLEARANCE` = 1 cm up, and touches it
  again). `CollisionMonitor` is a `stop` for
  `simulation.run`; it checks every sample and, for walls, obstacles and gates,
  the straight move of each sphere between two samples (conservative advancement,
  a contact within `SWEEP_TOLERANCE` = 1 µm); it reports the first contact
  (`Collision`: kind "room", "obstacle", "gate" or "floor", index, time and
  position inside the step).
- **Gates** stand upright and are crossed along their heading `yaw` (like a box's
  yaw). Their own axes: n along the heading, u to the right, v down. A gate is
  crossed when the centre of mass goes from n < 0 to n >= 0 between two samples and
  the point where it cuts the plane is in the opening (edges included).
- **Course files** (`courses/*.yaml`, read by `load_course`) are strict: unknown
  or missing keys, wrong types or sizes, anything outside the room and a start
  inside an obstacle are errors that name the place (`gates[1].width`). Positions
  NED (z down: 1.5 m up is z = -1.5), angles `yaw_deg` in degrees, stored in
  radians. The format is in the docstring of `campo/course.py`, and a test reads
  that example as a course so the two cannot drift apart.
- **Strict reading (`core.strict`, phase 15):** course and drone files are
  read by the same helpers (`keys`, `number`, `vector`, `build`, ...), which
  raise `FileError` with the place (`CourseError` and `DroneError` are
  kinds of it). YAML reads `1e-3` as text: the error says to write `1.0e-3`.
- **A course being drawn (phase 21):** `draft_course` and `course_problems` tell
  everything wrong with it; `course_from_dict` still raises the first. A question of
  the editor's page (`estribo.editor.QUESTIONS`, "course:...") is a function that
  changes neither the app nor a file, answered without the desktop's lock.
- **A drone made of parts (phase 22, `guarnes`):** FRD from the middle of the frame's
  plates; a part goes on a shelf, the top plate or under the bottom one, `forward`
  and `right` of the middle [m]. The catalogue (`catalog.yaml`) keeps its makers'
  units (mm, g, inches, rpm) and every part says its `source` and what of it is
  `estimated`; a motor is offered only with a propeller its maker tested on it. The
  parts are kept in the drone file's optional `build` section: read strictly, used
  by the hangar and to draw the drone, never to fly. What flies is the numbers above
  it. The hangar's questions ("hangar:...", `estribo.hangar.QUESTIONS`) follow the
  editor's rule: they change nothing and take no lock, and the page works out no
  number.
- **How a drone is drawn (phase 22b):** a drone has a `look`
  (`guarnes.look.look_of`), plain data in metres, FRD from the middle of its plates:
  where each part is and how large, from the same solids that are weighed, and what
  only a drawing needs (openings, colours, blades), from each part's `look` in the
  catalogue, with its source. No number that flies may come from a `look` (tested).
  A recording and an agent's world keep the parts (`build`), not the look: it is
  worked out when it is asked for, and a drone whose parts are gone from the catalogue,
  or whose rotors are no longer theirs, is drawn from its shape. In order: parts, 3D
  model, shape. The shapes are made in `tribuna/app/src/parts/`, z up, and handed over
  in the drone's axes. Silver holds a propeller that turns counter-clockwise seen
  from above, black a clockwise one.
- **Standing still at 100 Hz (phase 22):** a drone's floor contact must be stable
  under RK4 at rest: its rocking on the dampers and its sliding on the friction, on
  the lever of its height, each under 130 1/s (`guarnes.build._gear`).
- **Course checks (phase 15):** besides the room, every gate's frame must
  be clear of the obstacles and of the other frames, and its way (its
  opening, `CLEAR_WAY` = 0.5 m in front and behind) clear of everything:
  checked on samples `SPACING` = 5 cm apart against exact signed distances,
  on the safe side (it may refuse by up to 5 cm, never let an overlap
  through). A drone fits a course (`drone_fit`, `check_fit`) when it stands
  on its start clear of the walls, the ceiling, the obstacles and the frames
  (the floor is its gear's), and its hitbox's outline passes every gate
  level and centred; `CourseEnv` refuses a drone that does not fit with its
  margin. Random courses check the ways once, on the course drawn (the
  courses drawn are those of before, byte for byte).
- **Drone files (`picadero.drone`, `drones/*.yaml`, phase 15):** a `Drone`
  is a `MultirotorProfile` with the parameters of PX4's rate loop it flies
  (`px4`) and its randomisation ranges (`ranges`), and the `source` of every
  section (required: comments are lost when a file is read, and a drone
  travels inside its agents). Positions in `frame` frd or flu, measured
  from the centre of mass or from another point (`center_of_mass`); a
  hitbox from rotor discs, boxes cut into cells and spheres; the gear from a
  box's bottom corners or points, sized by its sink or given its springs.
  Left out, the gains are the Iris's (their units do not depend on the
  vehicle), PX4's parameters its defaults, the ranges `NARROWED`.
  THR_MDL_FAC is always 1 (Jineta's rotors are PX4's motor model inverted).
  `drone_to_dict` writes the explicit form; read back it is the same drone.
- **A real drone's PX4 (`picadero.px4_parameters`, phase 15):** its
  QGroundControl parameter file (or a PX4 airframe file) gives its rate loop;
  a loop that uses what the model leaves out (airmode, battery scale, gain
  compression, notch filters) is refused; PX4's allocation must be the
  profile's frame (its normalised mix within 0.05 of the profile's: a
  rotor 2 cm out of place on the Iris; PX4 scales positions out, so a +-1
  square is a square in metres); what differs without changing the mix
  (moment constants, a hover thrust off by more than 0.05) is noted.
- **An agent's world (`picadero.world`, phase 15):** an agent keeps the
  course, the drone, the realism (in full: sensors, ranges, PX4's
  parameters), the stop and the surroundings it was trained in, as JSON text
  in its info (`world`); `world_of(agent, course)` reads it back (an agent
  from before phase 15: the Iris and the realism of its label, on a course
  given). Whatever flies an agent again flies its world by default (its
  nominal drone where one drone flies: `World.nominal`).
  `realism_for(drone, realism)` gives a realism the drone's ranges and PX4
  where it draws drones or flies PX4's loop; the presets stay for the Iris
  as before. A recording keeps its course and drone's shape, not the world.
- **The automatic teacher (phase 16; `picadero.plan`, `schedule`,
  `teacher`):** a path is a C2 cubic spline by chord length, tabulated
  every 1 cm of arc length (point, unit tangent, curvature vector
  d2p/ds2); it is clear when a sphere of the drone's reach (`Hitbox.reach`)
  keeps the training's margin plus half a `SPACING` from everything at
  samples every `SPACING` (never an overlap between samples). A schedule
  is the fastest speed every drone of a file's ranges can fly (the worst
  end of every range at once; drag from its least to its most), in x = v^2
  on the path's table, by reachability (backward from rest, then
  forward). The teacher follows the path, not a clock: its command
  depends on the drone's state alone. Its numbers all come from the
  drone's profile and the ranges; the few rules that are choices (the
  half of the stop run kept as a buffer, a lap and a half of
  demonstrations, the straightenings tried) are named constants with
  their reasons. A drone file's `gains.position` (optional) is PX4's
  MPC_XY_P and MPC_Z_P unless given.
- **The teacher's recipe (phase 17, `picadero.teacher.learn`):** one place
  for how a policy learns from the automatic teacher (the lab over PX4's
  rate loop with the drone file's ranges, 96 demonstrators, PPO's
  `TEACHER_PPO`, `TEACHER_EXPLORATION`, `TEACHER_WEIGHTS` with 1 per metre
  after the finish, an evaluation every 4 updates, the copy judged first,
  the planned path kept in the recordings); `train_realism --teacher`, the
  survey and `taller train` all call it. `MEASURE_SEED` (12345) is where
  the 256 measuring drones are drawn.
- **How a lap ended after the finish (phase 17):** a lap that crossed the
  last gate and then touched something while stopping, or did not stop in
  time, is a crash or a time-out as before, and also `crossed` (the
  environment's info; `fly`'s result, where it counts every gate); a
  recorded one has every gate crossed (`recording.crossed_finish`);
  `training.endings` counts them, the log's `crashed_after_finish` and
  `timeout_after_finish` are among its crashes and time-outs.
- **A run's stages for the viewer (phase 17):** a folder whose stages are
  meant to play in an order is numbered (`1_teacher`, `2_copy`,
  `2_training`, `3_ppo`, `3_policy`): the viewer orders stages by their
  first recording's steps, then by name. A recording may keep the planned
  path of each course (`paths`, optional in the file; older readers skip
  it).
- **A lap** is judged by a `Referee` (the `stop` of the run): it starts at t = 0
  and ends "finished" (last gate crossed; lap time = that moment), "crashed" or
  "timeout". Gates count only in order and forward. It takes
  the hitbox and the gear as arrays, so `campo` still only imports `core`.
- **Simulation step order:** `pre_step(t, y)` (controllers) → one RK4 step →
  `post_step(y)` (e.g. renormalise the quaternion) → `stop(t, y)`.
- **Controllers** are dataclasses with `update(...)`, run once per step from
  `pre_step`; the ones with memory (integrals) have `reset()`. Per-axis gains are
  3-vectors: `[roll, pitch, yaw]` for the rate and attitude loops, `[north, east,
  down]` for the velocity loop. Gains are expressed so that they do not depend on
  the vehicle (angular acceleration per rate error, rate per attitude error,
  acceleration per velocity error). All the gains of one vehicle live in a
  `MultirotorGains` next to its profile (`IRIS_GAINS`).
- **Multirotor autopilot interface:** `Autopilot(vehicle, gains, dt)` is a
  callable; pass it as `pre_step`. Whoever flies the vehicle sets
  `autopilot.velocity_command` (NED [m/s]) and `autopilot.yaw_command` ([rad]).
  `RatePilot(vehicle, rate_gains, dt, landed)` is the other hook: it takes
  `thrust_command` [N] and `rate_command` [rad/s] (what a policy commands, and
  what PX4 accepts from a companion computer) through the rate loop; while landed
  its integral is held at zero, and it takes off when the thrust exceeds the
  weight. Both have a batch version (`BatchAutopilot`, `BatchRatePilot`).
- **Fixed-wing vehicle interface:** `FixedWing(params, propulsion=None, density,
  wind)`, built like `Multirotor` (holds a `RigidBody`, `derivative(t, state)`).
  Commanded through `surfaces` (`ControlSurfaces`, frozen: assign a new one) and
  `throttle` in [0, 1], both starting at neutral / 0. `propulsion=None` is a
  glider, i.e. "engine off" (throttle 0 with a propeller is not: it windmills and
  brakes). Signs as in the source: elevator > 0 trailing edge down (nose down),
  aileron > 0 rolls right, rudder > 0 yaws the nose left.
- **Trim:** `trim_level_flight(aircraft, speed, altitude, course)` returns a
  `Trim(state, surfaces, throttle, alpha, beta)` for wings-level flight (φ = 0) at
  that airspeed, and leaves the aircraft commanded with it.
- **Fixed-wing autopilot interface:** `FixedWingAutopilot(vehicle, trim, design,
  dt)` is a callable; pass it as `pre_step`. Whoever flies the aircraft sets
  `course_command` (direction of the ground velocity, clockwise from North [rad]),
  `altitude_command` [m] and `airspeed_command` [m/s]; they start at the trim. The
  design choices (limits, bandwidths, damping) are profile data
  (`SMALL_FIXED_WING_AUTOPILOT`, an `AutopilotDesign`); the gains are computed from
  them at the trim by `design_gains`. It runs at 100 Hz like the Iris.
- **Estimation:** the Kalman filter is a set of plain functions
  (`atalaya/kalman.py`) that take matrices and return new arrays; whoever uses it
  holds the state and the time. Every random process takes a seeded
  `numpy.random.default_rng`, so a run repeats exactly on any computer.
- Parameter classes validate their inputs in `__post_init__` and raise
  `ValueError` with a clear message. Inertia tensors go through
  `core.inertia.inertia_tensor` (symmetric, positive definite, triangle inequality)
  and are stored read-only.
- Use `zip(..., strict=True)` so sequences of different length fail loudly instead
  of being silently truncated (ruff B905).
- Dynamics expose `derivative(t, state) -> d(state)/dt`; integrators know nothing
  about physics.
- **Batch engine (`escuadron`):** the states of n drones are the rows of an
  (n, 13) array (more columns with the motor lag); every batch class takes n
  (`BatchMultirotor(params, n)`, ...), and all its drones share one vehicle
  profile (each may have its own numbers, phase 12) and one course. Each drone's memory
  (integrals, landed, previous sample, collision, passes) is its own row, and
  `reset(drones)` takes all (None), a boolean mask (n,) or indices. No operation
  mixes rows (sums over rotors or feet are loops over them, 3 x 3 products are
  `core.vector.matvec`), so a drone gives the same numbers alone or in any batch.
  Every batch module mirrors a reference one term by term and is tested against it
  to rounding (1e-12 per call, 1e-9 over flights); the reference stays the truth.
  An `if` per drone becomes a mask (`np.where`, all branches computed). Times can
  be one per drone (each on its own lap clock). Environment models are the
  reference's, called with arrays (altitudes (n,), positions (n, 3)).
- **Training environment (`picadero`):** `CourseEnv(course, n, profile, limits,
  weights, dt, action_repeat, lookahead)` has the shape of Gymnasium's interface
  without depending on it: `reset(seed)` → (observations (n, size) float32, info);
  `step(actions (n, 4))` → (observations, rewards (n,), terminated (n,),
  truncated (n,), info); `observation_space`, `action_space` (`BoxSpace`). Each
  drone is its own episode: one lap from standing on the floor; terminated by a
  crash or the finish, truncated by the time limit; restarted in the same step
  (its last observation in `info["final_observation"]`). The action, four numbers
  in [-1, 1], is collective thrust and body rates inside an `ActionLimits`
  envelope (by default the autopilot's); it is held for `action_repeat` physics
  steps (2: the policy acts at 50 Hz over the 100 Hz rate loop). The observation
  is in body axes (velocity, attitude matrix, rates, four points on each of the
  next `lookahead` openings, previous action), SI units. The reward of a physics
  step is progress towards the gate targeted at its start + a bonus per gate - a
  penalty per crash (`RewardWeights`); an environment step adds up its physics
  steps. A classical controller can fly through the same interface
  (`ActionLimits.actions`).
- **Training (`doma`, `picadero.training`):** the learning algorithm (`doma`:
  network, policy, PPO) imports only NumPy and knows nothing about drones; it
  trains on anything with `CourseEnv`'s shape. An `Agent` (observation
  normaliser, Gaussian policy, critic) is what training produces and what flies
  (`agent.act(observations)`: the mean action; with a generator, drawn from the
  policy); it is saved to one .npz with an `info` dictionary (what it was trained
  on, how). `CourseEnv` options of phase 11: `margin` (every hitbox sphere that
  much larger: a safety margin, 5 cm in training), `nearest` (the nearest
  surfaces in the observation, 4 on random courses), and the reward's `time`
  weight (0.25 per second in training). A policy is measured by its deterministic
  lap (status, lap time, closest approach) and by the success rate of laps flown
  with its own noise; on random courses, on courses it never saw (seed 2000; the
  courses that choose the best agent during training are seed 1000).
- **The classical baseline** of a course is the fastest robust lap of the
  velocity autopilot following the path through its gates (`picadero.baseline`,
  `sweep`): every copy with its settings changed by 2 % finishes, never within
  5 cm of anything. A policy is measured against it on the same course.
- **Realism (`picadero.realism`, phase 12):** `CourseEnv(..., realism=
  Realism(motor_lag, ground_effect, sensors, latency, randomization))`, every
  effect off by default (then everything is as before, bit for bit); `LAB` is a
  motion-capture lab with 20 ms of latency, `RANDOMISED_LAB` the same with
  every drone drawn anew each episode. The reward and the referee always judge
  the true flight. With the motor lag the state is 13 + one rotor speed per
  rotor (after the body's 13; every module reads the body's elements by
  position). A drone's own numbers (`BatchMultirotor.set_parameters`) are
  arrays only once they differ, and drone i flies as the reference
  `Multirotor(drone_params(i))`; the controller keeps the profile's numbers.
  The policy sees the onboard estimate (`atalaya.estimator`) as a state of 13
  in the rigid body's layout. Random draws (noise, drawn drones) come from the
  environment's `np_random`, seeded by `reset(seed)`; `fly` resets with a seed.
- **PX4's rate loop (`jinete.px4`, `escuadron.px4`, phase 14b):**
  `Realism(autopilot=PX4RateParams(...))` puts PX4's rate loop under the
  policy instead of Jineta's (`PX4RatePilot`, `BatchPX4RatePilot`: the same
  commands, thrust [N] and rates [rad/s], the same `landed` rule). Its
  parameters keep PX4's names and defaults (`MC_ROLLRATE_P` ...,
  `IMU_GYRO_CUTOFF`; tuples, so a `Realism` compares and hashes) and are read
  from a real drone's PX4. It runs once per physics step (100 Hz) on the true
  rates, or on a gyro with the sensors' noise; each rotor is sent signal x
  the drone's own maximum speed. A policy flies the loop it was trained on:
  the realism's label says which (`"PX4 rate loop"`), and so do the presets
  (`PX4_LAB`, `RANDOMISED_PX4_LAB`, whose drones are drawn from
  `randomization.NARROWED`).
- **Stop after the finish (`picadero.finish`, phase 12):** with
  `CourseEnv(..., stop=StopAfterFinish())` a lap counts only if the drone then
  stops (speed, tilt and rates small) within 3 s without touching anything; the
  lap time is still the crossing; the observation gets a flag (1 after the last
  gate).
- **The hover thrust (phase 20):** the normalised thrust (PX4's, 0..1) that holds
  a drone up: mass, propellers and battery in one number, 1 / thrust-to-weight.
  With `Realism(hover_thrust_error=e)` it is the observation's last number, as
  measured before the lap: the true one with an error uniform in +-e, the same all
  the episode; None (the default) leaves it out. A drone is timed for all but
  `schedule.RESERVE` (17.5 %) of its thrust, never slower than the weakest drawn
  one. The teacher uses only the measured number. A share that finishes is always
  given with the lap by thirds of thrust (`training.thirds`): a mean hides whether
  the strong drones are faster. A recipe is never judged on one seed of each.
  `riendas` measures it in a flight of its own (`--hover`) and refuses to fly such
  a policy without it.
- **Training on several processes (`picadero.parallel`, phase 12):** a
  `ParallelEnv` joins one environment per worker process as one with all the
  drones (the same numbers as one process); the environment is given as a
  picklable `make_env(index)` (`CourseEnvPart`, `CourseSetEnvPart`), and a
  script that starts workers keeps its work under `if __name__ ==
  "__main__":`.
- **Recordings (`picadero.recording`, phase 13):** a recording is one JSON
  file: the courses (`campo.course.course_to_dict`, the course file's
  contents), the drone's shape (`DroneShape`: rotors, spins, propeller radius,
  hitbox) and the laps (`Lap`: lap clock, positions, attitudes every
  environment step from the start to where the lap ended; status, lap time,
  gate passes, closest approach, where and when it touched something).
  Rounded for the eye (0.1 mm, 1e-5, 0.1 ms), nan written as null; written
  whole or not at all (a temporary name, then renamed). A training records
  the laps its evaluation already flies (the mean action's and 8 noisy ones,
  or 8 drawn drones, or one per validation course) as `out/laps/<steps>.json`
  with the agent that flew them as `out/agents/<steps>.npz` (`<steps>` the
  agent's own, 12 digits); `train(..., record=True)` by default, and the
  examples' `--no-record`. A recording is for looking at; its agent flies it
  again exactly (`examples.record_agent`).
- **The simulator never draws.** It produces data (states and events over time);
  visualisation is a separate layer that reads that data: `tribuna` (phase
  13), outside `jineta/`. It draws in NED as the simulator computes (the
  camera's up is -z), its meshes follow `campo`'s shapes exactly (tested on
  the collision surfaces). Python reads the files and makes the shapes
  (`tribuna/server.py` serves them on this computer only); the page
  (`tribuna/web/`, compiled from `tribuna/app/`, JavaScript: React,
  react-three-fiber, Mantine since phase 18) plays and draws them, its
  playback in a module without three.js (`tribuna/app/src/playback.js`)
  tested with node; the drones from their 3D models (`tribuna/models/`, in
  their body axes) when one fits their shape. Its axis of steps is the training's own
  clock (steps run, stage after stage), not the agents' steps: a second stage
  starts from an earlier best agent. Trajectories are never averaged; what can
  be averaged (how episodes ended, lap times) goes in charts beside them.
  A preview (phase 15, `tribuna.preview`) is a recording made in memory: a
  course and a drone standing on its start (a lap `standing`, never flown),
  shown without the training's charts.
  The command line opens a run at `#/run` and a course at `#/preview`.
  Only the browser sees the part after `#`. Keep the server URL returned
  by `start` bare so that the API and `/?film` still work. One server
  serves one active source. Only Python chooses the files.
- **Desktop (phase 19).** Use `?desktop` for the shell. Hash navigation
  stays within the page. Only the exact local desktop URL gets native
  commands through the bridge. Replace the feed on a source change.
  Keep drafts across screens and require saved YAML for checks and training.
  User files live in a configurable workspace, preferences in LocalAppData.
  Each training owns a sibling reservation and a spawned process. Check
  for cancellation at stage boundaries and PPO updates. Treat completion
  separately from having written a recording or having a policy file.
  A completed run has a permanent `jineta/summary.json`. Live training uses
  atomic `jineta/progress.json` snapshots. Keep JSON metadata out of the
  run root so the viewer can discover the stages. Count PPO updates on
  the run axis and retain the saved agent's own step count separately.
- **The builder (`taller`, phase 15):** outside `jineta/`; `check` reads
  files as a training does and says what they make or what is wrong and
  where (exit code 1); `new` copies the first course or the Iris as a
  template and never writes over a file.
- **From a policy to PX4 (`riendas`, phase 14):** outside `jineta/`, like
  `tribuna`. PX4 takes collective thrust normalised to 0..1 (1: every rotor
  at full thrust, through PX4's allocation, `jinete.px4`) and body rates
  [rad/s] FRD; its estimate comes as ODOMETRY (NED, BODY -> NED), asked at
  100 Hz. A `Pilot` flies one drone from timestamped samples (the course's
  referee judges them, the room existing only in Jineta; the policy acts
  every 0.02 s; safety: tilt beyond 110 deg, 0.1 s without samples, an older
  sample ignored) and says how a lap ends: hold, kill or land. An
  `OffboardFlight` runs it over a `Link` (pymavlink): a second of setpoints,
  offboard mode, arming, PX4's spool-up, the lap, the end; nothing is sent
  once PX4 has left offboard mode. Each setpoint carries the time of the
  sample it answers. Clocks and sleeps are given to it, so tests run whole
  flights step by step against a stand-in (`StandIn`: Jineta playing PX4).
  PX4's frame is put on the course's at the start only when asked
  (`--align`, for SITL). The stand-in's latency is the total from a sample
  to the rate loop (phase 15): each setpoint is due at its sample's time
  plus the latency; one later than that is flown at once and counted.
- Type hints and docstrings on every public function.
- Every physics module ships with tests against known analytic results.
- Git: pull when starting, commit + push when finishing. Small commits, clear
  English messages.

## 4. Architecture

Today:

```
jineta/
├── jineta/
│   ├── core/       # physics engine: integrators, point mass, rotating and rigid
│   │               #   body, quaternions, inertia, environment interfaces, run
│   │               #   loop; strict (reading the files users write)
│   ├── campo/      # environment: atmosphere.py (ISA), wind.py, indoor.py (room
│   │               #   and obstacles by signed distance), gates.py (frames and
│   │               #   crossings), collision.py (collisions in flight),
│   │               #   referee.py (gates in order, lap time, end of a lap),
│   │               #   course.py (course files, their checks, a drone's fit)
│   ├── jinete/     # vehicles: aero, multirotor (with motor lag), control
│   │               #   (multirotor autopilot), px4 (PX4's rate loop and
│   │               #   allocation), contact (landing gear on the floor),
│   │               #   hitbox (collision spheres), proximity (ground
│   │               #   effect), fixed_wing, propulsion, trim, stability,
│   │               #   fixed_wing_control, profiles
│   ├── atalaya/    # estimation: kalman.py, estimator.py (sensors: motion
│   │               #   capture, IMU; the onboard estimate, many drones)
│   ├── escuadron/  # batch engine: quaternion, rigid_body, multirotor, contact,
│   │               #   control (whole autopilot, rate pilot), px4 (PX4's
│   │               #   rate loop for many drones), collision,
│   │               #   referee, simulation (BatchFlight: n drones flying laps,
│   │               #   reset per drone)
│   ├── guarnes/    # the hangar's calculations (phase 22, "tack"): solids (mass,
│   │               #   centre, inertia), battery, powertrain (motor and
│   │               #   propeller from a bench test), tuning (PX4's gains and
│   │               #   their margins), catalog (.yaml and its reader), build
│   │               #   (a recipe -> a vehicle -> a drone file), look (what to
│   │               #   draw of it, phase 22b)
│   ├── doma/       # learning: network (MLP, backpropagation, Adam), policy
│   │               #   (Gaussian policy, critic, normaliser, Agent), ppo
│   └── picadero/   # training layer: spaces (action, observation, surroundings),
│                   #   reward (and end of an episode), env (CourseEnv), baseline
│                   #   (the classical path follower and its sweep),
│                   #   gymnasium_adapter, training (train, evaluate), courses
│                   #   (random courses, many courses at once), parallel
│                   #   (workers), realism, randomization, finish (stop after
│                   #   the last gate), recording (recorded laps), drone
│                   #   (drone files), px4_parameters (a drone's PX4
│                   #   parameters), world (what an agent was trained in),
│                   #   plan (the automatic teacher's path, phase 16),
│                   #   schedule (its timing), teacher (the teacher and
│                   #   its copy), imitation (a copy of a teacher)
├── tribuna/        # the viewer of recorded flights (phase 13): run (a run
│                   #   folder read as it grows), geometry (course and drone as
│                   #   meshes), server (what the page asks for), __main__
│                   #   (python -m tribuna: the server and the window), app/
│                   #   (the page's sources, phase 18: App.jsx, playback.js, engine.js,
│                   #   panels/, scene/, parts/ (a drone's parts, by code,
│                   #   phase 22b); package.json), web/ (the compiled
│                   #   page and LICENSES.txt), models.py and models/ (the
│                   #   drones' 3D models), preview (a course and a drone
│                   #   before they fly, with the teacher's path), film (the
│                   #   viewer filmed, phase 17)
├── estribo/        # native shell, Builder documents, the course editor's
│                   #   and the hangar's questions (editor.py, phase 21;
│                   #   hangar.py, phase 22; their screens are in
│                   #   tribuna/app/src/editor/ and hangar/), training
│                   #   controller, job lifetime and portable runtime checks
├── tools/          # portable build and live worker benchmark,
│                   #   drone_models (the 3D models from PX4's Gazebo models,
│                   #   phase 18; trimesh, not in requirements.txt)
├── riendas/        # from a policy to PX4 (phase 14): observation (what
│                   #   the policy sees, for one drone), pilot (a policy flying
│                   #   from state samples: lap, safety, commands, recording),
│                   #   mavlink (PX4 in offboard mode over MAVLink), hover
│                   #   (the hover thrust measured, phase 20), standin
│                   #   (Jineta playing PX4), sih (PX4's SIH as the Iris),
│                   #   frame (PX4's frame on the course's), steps (rate-loop
│                   #   step responses), px4log (PX4's flight log of its
│                   #   rate loop, a test fixture), __main__
│                   #   (python -m riendas), SITL.md (PX4 in WSL2),
│                   #   FIRST_FLIGHTS.md (a protocol for a real drone)
├── taller/         # the builder (phase 15): check (course and drone files
│                   #   checked and described), train (from the two files
│                   #   to a policy, phase 17), __main__ (python -m taller)
├── docs/demo/      # the demo video and its loop (phase 17)
├── tests/          # and tests/data (PX4's logged rate loop), tests/web
├── courses/        # course files (YAML)
├── drones/         # drone files (YAML): iris.yaml (the template), x500.yaml
├── policies/       # trained policies kept in the repository (.npz)
├── examples/       # runnable scripts (python -m examples.<name>)
├── pyproject.toml  # pytest + ruff configuration
├── DESIGN.md
└── README.md
```

Dependency rule: `core` imports nothing of the project; `campo` and `jinete` import
`core`; layers that compose others (world, batch engine, training) sit on top and
are never imported by the engine: `escuadron` imports `core`, `campo` and
`jinete`; `atalaya` imports `core` and `escuadron.quaternion` (its estimator
works on stacks); `doma` imports only NumPy; `guarnes` imports `core` and
`jinete` (a drone's numbers from its parts; it flies nothing); `picadero` imports
all of them and
nothing in `jineta` imports `picadero`. `tribuna` sits outside `jineta/`: it
imports `jineta` (to read recordings and courses, and for quaternions), never
runs the physics, and is used by demos and the desktop. Within it, only its
`__main__.py` imports pywebview (and only to open the window), only its
`film.py` Playwright (and only to film); its preview plans the teacher's
path (`picadero.plan` and `schedule`: geometry, no flight). `riendas` (phase 14) also sits
outside: it imports `jineta`, and nothing in `jineta` or `tribuna` imports it;
only its `mavlink.py` imports pymavlink. `taller` (phase 15) sits outside
too. It imports `jineta`. The desktop coordinates `taller` and `tribuna`.
The engine, viewer and command-line trainer have no desktop dependency.

## 5. Roadmap

| Phase | Content | Status |
|---|---|---|
| 1 | Integrators (Euler, RK4) | ✅ Done |
| 2 | Point mass: gravity + drag, simulation loop | ✅ Done |
| 3 | Rotation: quaternions, Euler's equations | ✅ Done |
| 4 | Full 6-DOF rigid body | ✅ Done |
| 5 | Environment: ISA atmosphere, wind | ✅ Done |
| 6a | Quadrotor (Iris profile) + cascaded attitude/velocity control | ✅ Done |
| 6b | Fixed-wing model (aero coefficients, propeller, trim, modes, autopilot) | ✅ Done |
| 6c | Estimation groundwork: linear Kalman filter | ✅ Done |
| 7 | Project goal, repo reduced to the engine, new README and DESIGN | ✅ Done |
| 8 | Indoor world: room, floor, gates, obstacles, collisions; course files | ✅ Done |
| 9 | Fast batch engine (many drones at once), checked against the reference | ✅ Done |
| 10 | Training environment (observation, action, reward) + classical baseline | ✅ Done |
| 11 | **MVP:** the Iris learns the course (reinforcement learning) | ✅ Done |
| 12 | Realism for the real drone: motor lag, ground effect, sensor noise, latency, randomised parameters | ✅ Done |
| 13 | 3D viewer of recorded flights | ✅ Done |
| 14 | Towards the real drone: its profile, PX4 software-in-the-loop, offboard interface | ✅ Done |
| 14b | PX4's rate loop in training, narrowed ranges, the stand-in as the training's world | ✅ Done |
| 15 | Builder: any user defines the environment and the drone profile | ✅ Done |
| 15b | The X500 learns its randomised lab from a copy of the classical controller | ✅ Done |
| 16 | The automatic teacher: any drone, any course, no hand tuning | ✅ Done |
| 17 | Final README, demo video, `taller train` | ✅ Done |
| 18 | New interface and real 3D models (React, react-three-fiber, Mantine, glTF) | ✅ Done |
| 19 | Jineta as a Windows program with a menu (pywebview's native menu, trainings started from the app, PyInstaller) | ✅ Done |
| 20 | The drone's thrust as an observation: each drone at its own pace | ✅ Done |
| 21 | Course editor: a course built in 3D with the mouse, checked and flown on the spot | ✅ Done |
| 22 | Hangar: a drone built from parts (frame, motors, propellers, battery, load) | ✅ Built; the author has to try its screen on Windows |
| 22b | Parts that look like what they are: carbon, motors, blades, wherever a drone is drawn | ✅ Done |
| 22c | Loose ends: the ones worth fixing now, and the list put in order | Next |
| 23 | A library of real drones, to fly, compare and start from | Planned |
| 24 | The first real drone (21 until December 2026) | Waits until the author has one |

Each phase's step plan is drawn up with the author at its start and written here.
What each phase is meant to deliver:

- **8 — Indoor world.** A room is a box (floor, walls, ceiling); a gate is a frame
  the drone must pass through, in order; an obstacle is a simple solid (box,
  cylinder). Collisions are checked against the drone as a sphere (its rotor
  diagonal) first. A gate is crossed when the path between two samples crosses the
  gate's plane inside its opening, interpolated inside the step. The course is a
  YAML file (start, gates, obstacles, room), strict like every input file. A
  matplotlib figure shows the course and a flight. Tests: crossings and collisions
  against hand-computed geometry.
- **9 — Fast batch engine.** Training needs millions of steps: the reference
  engine does ~1 000 steps/s (Iris + autopilot at 100 Hz, ~10× real time on one
  core, measured at the end of phase 7); Swift, the drone that beat human racing
  champions, trained on the equivalent of a month of flight in under an hour
  (over 700× real time). The batch engine flies N drones as one array operation
  (NumPy first), and must agree with the reference engine to rounding (1e-9) for
  every drone. The speed-up is measured, not assumed.
- **10 — Training environment.** The standard reinforcement-learning interface
  (Gymnasium: `reset`, `step`): observation (first the true state, relative
  position of the next gates), action (collective thrust + body rates, executed by
  the existing rate loop), reward (progress along the course, a penalty for a
  crash, a bonus per gate), end of episode (crash, last gate, time limit). The
  classical baseline flies the same course with the existing velocity autopilot
  through the gate centres, and gives the time to beat.
- **11 — MVP.** Train a policy (PPO is the usual first choice) on one course, then
  on courses with randomised gates; compare lap time and success rate with the
  baseline. The library (e.g. Stable-Baselines3, which brings PyTorch) is chosen
  at the start of the phase.
- **12 — Realism.** What separates a policy that works in simulation from one
  that works in a real room: motor time constants, ground and ceiling effect,
  battery sag, sensor noise and delay, and the vehicle's parameters randomised
  during training so the policy does not depend on numbers that are only
  approximately right.
- **13 — 3D viewer.** A separate program (outside `jineta/`, it never runs the
  physics) that shows recorded flights in 3D: the room, the gates, the
  obstacles and the drone with its attitude. Proposed by the author at the end
  of phase 12, to be planned with him at the start of the phase: **see a policy
  learn, live and afterwards.** The training only writes data: every so many
  updates it records a few whole laps of the agent of that moment (the laps its
  evaluation already flies in the main process: the mean action, and some with
  the policy's noise) to a file in its run folder. The viewer watches that file
  and draws each new lap as it arrives (live, while training goes on; if the
  viewer is slow or closed, the training does not notice), or replays the whole
  file afterwards; the last laps stay drawn as fading trails, so the change from
  crashing to finishing shows; beside them, the numbers that can be averaged
  (share of laps finished, lap time, crashes). Trajectories are not averaged: the
  average of two paths, one into the pillar and one past it, is a path nobody
  flew. Together with agents saved every so often (loose end 43), any agent of a
  training can be flown again and shown. A training started before this exists
  records nothing of it.
- **14 — Towards the real drone.** The 3DR Iris is long discontinued and too big
  and slow for a racing course (1.5 kg, thrust-to-weight 1.9), so the real vehicle
  will be a current PX4 quadrotor (or a smaller research platform), added as a
  profile from its own measured data. The policy is flown first in PX4
  software-in-the-loop, then on the vehicle. A real drone indoors has no GPS: it
  needs its position from a motion-capture system or onboard vision.
- **15 — Builder.** Environments and profiles written by any user, validated with
  clear errors, from files first; a graphical editor only if it earns its place.
- **16 — The automatic teacher.** Given a drone file and a course file, and
  nothing tuned by hand, a timed path through the gates that the drone's
  weakest draw can fly, a controller that follows it with the drone's own
  gains, a policy that imitates it and PPO that makes it faster. Measured
  on random courses with the Iris and the X500. Planned with the author at
  its start; see phase 15b's entry for its starting point.
- **17 — Final README, demo video.** The demo shows what phase 16 makes
  true: a drone and a course in, a policy that flies them out.
- **18 — New interface and real 3D models.** Agreed with the author at the
  end of phase 17: the viewer's page and its drones are rebuilt on public,
  widely used libraries, so it no longer looks hand-made: React with
  react-three-fiber and drei over three.js for the 3D scene, Mantine for
  the interface, real glTF models (the X500 from PX4-gazebo-models, the
  same model its physics numbers come from), compiled with Vite and the
  compiled page kept in the repository (running Jineta needs no Node.js;
  changing the page does). Its screens are designed already for the app
  with a menu of phase 19. The drone list fits any number of drones (a
  summary on top, a list that scrolls: with 64 it ran off the screen).
- **19 — Jineta as a program with a menu.** A Windows `.exe`
  (PyInstaller) with pywebview's native menu, trainings started from the
  app (`taller train` with continuous progress and `--overwrite`: loose
  ends 85, 87), the viewer, the preview and the builder in one window.
- **20 — The drone's thrust as an observation** (loose ends 70, 76, 77):
  the drone's hover thrust, measured by `riendas` before the lap (PX4 does not
  send its estimate), and a teacher timed for each drawn drone, so a policy can
  be faster than the weakest drone's lap.
- **21 — The first real drone** (`riendas/FIRST_FLIGHTS.md`).

**Phase 7 — done.** The project's goal was set (indoor training simulator, MVP
above); the repository was reduced to the physics engine (core, environment,
vehicles, Kalman filter) and its examples; README, roadmap and this document were
rewritten. Tests: 346, ruff clean.

**Phase 8 — done.** The indoor world: geometry by signed distance, ground contact
and a landed state for the autopilot, collisions with a hitbox of spheres, gates,
a referee and course files, and a first course flown by the Iris. A step 4b was
added during the phase (the drone's shape). Tests: 594, ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Decided with the author: the
drone starts each lap landed on the floor and takes off (so the phase brings a
ground contact model), and gates are rectangular or circular from the start.
1. ✅ **Geometry** (`jineta/campo/indoor.py`): the room (a box: floor, walls,
   ceiling), obstacles (boxes with a yaw, vertical cylinders), all through their
   signed distance, for one point or many at once. Tests: distances by hand (3-4-5
   and 2-3-6-7 triangles); the yaw is a heading (checked at 30°, where its sense
   shows); a distance never changes faster than the point moves; outside a convex
   shape its gradient has length 1.
2. ✅ **Ground contact** (`jineta/jinete/contact.py`, `IRIS_LANDING_GEAR`): a
   spring-damper at the landing-gear points, with smoothed Coulomb friction
   (penalty method); `Multirotor(..., contact=GroundContact(gear))`. Tests: at rest
   the Iris sinks exactly mg/(4k) = 1 mm and the state is an equilibrium (1e-12); a
   drop bounces as the exact solution of the model says (rebound within 0.2 %),
   with a restitution above the textbook e = exp(−ζπ/√(1−ζ²)) (changed from the
   plan, see the decision log); a slide brakes in the closed-form time (≈ μg); every
   mode at rest is stable with RK4 at 100 Hz, and a little more damping or less slip
   speed is not; a rough landing ends at rest and level.
3. ✅ **Take-off and landing with the autopilot** (`LandDetection`,
   `Autopilot(..., landed=True)`): on the ground the motors are stopped and the
   integrators held at zero; asked to climb faster than 0.2 m/s it takes off; in
   flight it detects a landing from its speed and its own thrust. Tests: waiting 1 s
   or 5 s on the ground gives the same take-off to the last bit; the take-off is
   the climb it would fly in the air (within 0.005 m/s after 1 s), straight up; a
   0.5 m/s landing is detected 1.3 s after touching and ends exactly at rest; never
   a landing in the air (hover, braking, a 5 m/s descent).
4. ✅ **Collisions in flight** (`jineta/campo/collision.py`, `jinete/hitbox.py`,
   `Room.wall_clearance`, `IRIS_BOUNDING_SPHERE`): the drone's spheres against walls,
   ceiling and obstacles; the floor by the landing gear, a crash once the drone has
   left it; the moment of contact interpolated inside the step. Tests: straight at a
   wall, the ceiling, a crate or a pillar, the moment exact (1e-9); spheres placed
   with the attitude; the earliest contact inside a step wins; a free fall onto the
   floor within g dt²/(8v); standing still and taking off are not crashes, coming
   back down is; the tunnelling limit measured (a thin wall needs a step longer
   than 2R + w, 79 m/s for the Iris; a graze misses at most the depth of a chord as
   long as the step, 1.2 cm at 20 m/s).
4b. ✅ **Shape of the drone with several spheres** (added during step 4;
   `rotor_spheres`, `box_spheres`, `union`, `IRIS_HITBOX`): one sphere per rotor and
   nine for the body (3 x 3 cells of its collision box) instead of one around
   everything: 0.275 m high instead of 0.769 m. Tests: the rotor cylinders and the
   whole collision box inside the spheres (sampled); its reach up, down, forward and
   sideways by hand; climbing to the ceiling it touches 0.233 m higher, rolled 90°
   0.197 m sooner than level; nose first into a wall at 0.280 m; take-off and hover
   still no crash; the tunnelling limit measured again (58 m/s head on; grazes up to
   3.1 cm at 20 m/s).
5. ✅ **Gates, rectangular and circular** (`jineta/campo/gates.py`,
   `CollisionMonitor(..., gates=...)`): crossing between samples, through the
   opening and in the right direction, with the fraction of the step interpolated;
   the frame (four square bars, or a torus) is an obstacle reported as "gate".
   Tests: frame distances by hand (3-4-5, 5-12-13), the rectangle equal to its four
   bars and the torus to its centre circle (brute force); the yaw is a heading;
   distance properties; straight, slanted and backward crossings (exact fractions),
   moves that miss the opening, edges, the opening judged where the plane is cut;
   one crossing in a sampled flight at the exact moment; a frame hit as "gate".
6. ✅ **Course and referee** (`jineta/campo/referee.py`): gate order, lap time,
   end by crash, finish or time limit. Tests: three gates in order with exact
   moments; a later gate first and a gate crossed backwards do not count (and the
   gate can be flown again); a crash ends the lap; a finish 2 ms before a crash in
   the same step is a finish, a crash 2 ms before a gate is a crash; time limit;
   reset repeats a lap.
7. ✅ **Course files in YAML** (`jineta/campo/course.py`,
   `courses/first_course.yaml`, `jinete.contact.resting_height`): a strict format
   with clear errors, and a first course (18 x 10 x 4 m, four gates, a pillar and
   two crates). Tests: the first course and the documented format load; optional
   parts; 19 mistakes in the format and 7 in the layout, each with its place in the
   message (and the z-down hint for a gate below the floor); the file is named in
   the error; the start stands on the floor at its heading; the course builds its
   monitor and referee; a straight lap of a course finishes at the exact moment.
8. ✅ **See a flight** (`examples/iris_course.py`): the Iris takes off from the
   floor, flies at 3 m/s straight at each gate centre with its velocity autopilot
   and finishes the first course in 8.81 s; the figure shows the course from above
   and from the side, the path coloured by speed and the crossings. Tests: the lap
   finishes with the four gates in order and no contact (lap time as a regression
   value, ±0.02 s); it starts on its gear and stays inside the room; every crossing
   point is on the gate's plane, inside the opening.
9. ✅ **Close the phase**: this document and the README.

**Phase 9 — done.** The batch engine (`jineta/escuadron/`): the rigid body, the
multirotor forces, the floor contact, the whole autopilot, the collision monitor
(with the swept check) and the referee for n drones at once, and the batch loop
with each drone on its own lap clock and reset on its own; every part equal to
the reference to rounding, a drone's numbers independent of its batch. The
reference was made 1.7 times faster without changing a number (`core.vector`) and
its collisions are now checked between samples too (loose end 26). Measured
speed: ~40 times the reference from ~1 000 drones (~440 times real time at 1 024
drones on the author's computer). Tests: 688, ruff clean.

Plan agreed with the author at the start of the phase
(each step: tests green, ruff clean, commit + push). Decided with the author: the
batch engine carries the whole multirotor cascade (velocity, attitude, rate, landed
state), not only the rate loop the policy needs; all the drones of a batch fly the
same course (arrays shaped so that a course per drone can come in phase 11); and
loose end 26 (grazes missed between samples) is closed in this phase, in the
reference first. The batch engine lives in `jineta/escuadron/` (a squadron: many
riders moving together).
1. ✅ **Measure the reference, and speed it up without touching the physics**
   (`examples/benchmark.py`, `jineta/core/vector.py`): a lap of the first course
   timed (best of several runs) and profiled. `np.cross` took over half of the
   lap; `vector.cross`, the formula written out, gives the same numbers bit for
   bit and the lap runs 1.7 times faster with exactly the same states. Tests:
   equal to `np.cross` bit for bit for single pairs and stacks with broadcasting
   (components over 16 orders of magnitude), basis vectors, perpendicular to both,
   wrong shapes rejected.
2. ✅ **Batch rigid body** (`escuadron/quaternion.py`, `escuadron/rigid_body.py`,
   `core.vector.matvec`): rotation matrices, quaternion derivative, Euler's
   equations and the renormalisation for N drones at once, states (N, 13). Tests:
   every drone equal to `RigidBody.derivative` (500 random seeded states, full
   inertia tensor, 1e-12; measured 4e-15); 2 s of RK4 with state-dependent forces
   equal to the reference flights (1e-12; measured 7e-15); the quaternion
   derivative bit for bit, matrices and normalisation within 1e-15; a drone alone
   or among 1000 gives the same numbers bit for bit; free fall of tumbling bodies
   exact; one time per drone reaches the force model; invalid mass and inertia
   rejected, inertia read-only.
3. ✅ **Batch multirotor forces and floor contact** (`escuadron/multirotor.py`,
   `escuadron/contact.py`): rotors through the mixer, rotor drag, body drag, the
   landing gear. Tests: every drone against `Multirotor` with `GroundContact`
   (400 states from 0.3 m up to 0.1 m below the floor, any attitude, rotor
   commands below zero and above the maximum; with the defaults, and with a density
   changing with height and a constant wind; 1e-12), and without contact; the
   contact alone against the reference on two floor heights (feet touching, in the
   air, and sinking points the floor does not push); the Iris standing on its gear
   is at rest (1e-12); a drone alone or among 1000 bit for bit; the 882 rotor
   commands of the reference lap replayed by three drones (open loop): each within
   1e-9 of the reference states (measured 2.1e-13), the three identical bit for
   bit.
4. ✅ **Batch rate loop** (`escuadron/control.py`: `BatchRateController`,
   `rotor_speeds_for_wrench`): integrators, anti-windup, mixer clipping, reset per
   drone. Tests: the mixer's inverse with both clips against the reference (500
   wrenches); 300 updates of 50 drones with random commands and states, rotor speeds
   and integrals equal to the reference's, the anti-windup reached; 3 s of flight
   of 12 drones with commands changing every 0.5 s, each within 1e-9 of its
   reference flight (measured 1.6e-14, up to 29 m/s and 4 rad/s); the exact
   discrete first order of the P-only loop on each axis; a drone alone or among
   1000 bit for bit; reset of some drones (indices, mask) or all.
5. ✅ **Batch attitude and velocity loops, landed state and land detection**
   (`BatchAttitudeController`, `BatchVelocityController`, `BatchAutopilot`;
   quaternion product, conjugate, rotation vector and `from_matrix` on stacks): the
   whole `Autopilot` for N drones. Tests: the quaternion functions against the
   reference on random attitudes, both signs of w, tiny rotations, half turns and
   half turns tilted 1e-6 (every branch of Shepperd's method); the attitude loop
   (clipping included) and 200 updates of the velocity loop for 40 drones (tilt,
   thrust and integral limits reached) equal to the reference's; four drones of one
   batch standing on the floor wait, ask to climb too slowly, take off at different
   moments, climb, turn, descend and land: each within 1e-9 of its reference flight
   (measured 4.8e-14) and landed at the same steps; a drone alone or in the batch
   bit for bit; drones that stay landed keep their loops at zero, a drone declared
   landed in the air takes off from clean loops, reset of some drones keeps
   `landed`; the lap of the first course flown by three drones of a batch with the
   reference's gate order: each within 1e-9 of the reference lap to its last step
   (measured 3.9e-14), the three identical bit for bit.
6. ✅ **Collisions between samples in the reference** (loose end 26, closed;
   `CollisionMonitor` swept check, `SWEEP_TOLERANCE`): each sphere checked along
   its straight move between two samples by conservative advancement, not only at
   the samples. Tests: the thin wall the samples jump at 80 m/s is found at every
   phase, at the exact moment; grazes of a pillar at 20 m/s from 2 µm deep to past
   the deepest the samples miss, at 17 phases, all found within 2e-5 s of the
   first touch; passing 10 µm or 1 mm away is not a contact, within 1 µm is; a
   graze between samples beats a contact at the sample in the same step; the move
   is the chord (a sphere turned 90° in one step touches a post the chord crosses,
   at the exact fraction); far from everything nothing is advanced; the Iris's 13
   spheres' grazes are found. Every earlier collision, gate, referee and course
   test still passes unchanged (the lap of the first course: same states, same lap
   time, no advancement run).
7. ✅ **Batch collisions, gates and referee** (`escuadron/collision.py`:
   `BatchCollisionMonitor`; `escuadron/referee.py`: `BatchReferee`,
   `forward_crossings`, `batch_referee`): status per drone (codes FLYING,
   FINISHED, CRASHED, TIMEOUT), lap time, passes; a drone whose lap ended is not
   judged again (nor checked by the monitor) until it is reset. Tests: 95 sampled
   flights in the first course (random places, speeds, accelerations, headings,
   tilts and turns; drones taking off from the floor and coming back down, three
   standing on their gear all along, twelve grazing the pillar at 20 m/s from 5 µm
   to 2 cm deep, seven of them only between samples): every collision (kind,
   index, moment, place, 1e-9) and `airborne` as the reference monitor's, every
   kind of contact present; margins as the reference's; a drone alone or in the
   batch bit for bit; only the chosen drones checked and reset. Laps: the reference
   lap, the same lap moved sideways and up, flown backwards, and random flights,
   with the course's time limit and with 3 s: every status, end and pass (gate,
   moment, point, 1e-9) as the reference referee's (the reference lap finishes at
   8.8145 s); forward crossings of 3000 random moves through a rectangular and a
   circular gate as the gates' own; in one batch a finish 2 ms before a crash, a
   crash 2 ms before a gate, and a crashed drone reset onto a lap it finishes; a
   drone on its own clock repeats the lap time of another; ended laps are not
   judged again.
8. ✅ **Batch loop** (`escuadron/simulation.py`: `BatchFlight`;
   `examples/batch_course.py`: the gate guidance for n drones, `fly_laps`, and the
   speed against N): `step` (controller, RK4 and renormalisation, referee; returns
   the laps that ended in that step) and `reset` of chosen drones; each drone on its
   own lap clock; a drone whose lap ended stays where it ended. Tests: four Iris
   at 2, 2.5, 3 and 4 m/s in one batch fly the first course as the reference
   engine flies it at each speed (states within 1e-9 at every step, the same end,
   moment and passes; the 4 m/s one clips gate 2's frame, as measured in phase 8);
   a drone that crashes and starts its next lap at once repeats its first lap bit
   for bit, while the other drone flies exactly as in a batch where nobody is
   reset; each lap's end is reported once; `fly_laps` restarts each drone on its
   own; inconsistent input rejected. Speed (table below).
9. ✅ **Close the phase**: this document and the README.

**Phase 10 — done.** The training environment and the classical baseline, in a
new package `jineta/picadero/` (the riding school where horse and rider train):
the rate pilot with a landed state (reference and batch), the action and the
observation, the reward and the end of an episode, `CourseEnv` (n drones, each
its own episode, checked against the reference engine), and the baseline, whose
robust best lap of the first course, 6.77 s, is the time to beat. On the way the
batch engine got a third faster (loose end 29) and an unloading gear's hop stopped
counting as a take-off. Tests: 777, ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Decided with the author: the environment has the
shape of Gymnasium's interface (`reset(seed)`, `step(action)` returning
observation, reward, terminated, truncated, info; spaces with limits and shape)
without depending on the library, which cannot be installed in Claude's
workspace; a thin adapter to the library chosen in phase 11 comes at its start
and is checked there with Gymnasium's own environment checker. The policy acts
at 50 Hz: each action is held for two steps of the physics and the rate loop
(100 Hz) (loose end 8). Loose end 29 (+40 % for the batch) is the first step.
1. ✅ **Speed: the overhang formula written out** (loose end 29,
   `campo.indoor._distance_from_overhangs`, used by boxes, the room, columns and
   gate frames): the two or three components added and compared one by one
   instead of NumPy's reductions. Tests: equal to the old formula bit for bit on
   100 000 random overhangs (2 and 3 components, 12 orders of magnitude, zeros,
   points inside) and one point at a time; every geometry, collision, gate,
   referee, course and batch test unchanged. Speed (Claude's workspace, before
   and after alternated twice in one session): the batch at 1 024 drones from
   ~59 000-64 000 to ~86 000-88 000 drone-steps/s (+~45 %); the reference lap
   unchanged within the noise (~1 500-1 600 steps/s both). On the author's
   computer (after the phase): 43 764 to 58 093 drone-steps/s (+33 %).
2. ✅ **Rate pilot with a landed state** (loose end 32; `jinete.control.RatePilot`,
   `escuadron.control.BatchRatePilot`; `campo.collision.TAKEOFF_CLEARANCE`): the
   entry point of a policy (collective thrust and body rates through the rate
   loop), with the landed state of PX4: while landed the rate integral is reset
   before and after each update; it takes off when the commanded thrust exceeds
   the weight, and never lands again by itself. Found on the way: a gear that
   unloads without a take-off (90 % of the weight) lifts its feet a fraction of a
   millimetre, which the monitor took for a take-off, and the feet coming back
   down for a floor crash. A vehicle has now left the floor once every gear point
   is more than 1 cm up (reference and batch). Tests: 2 s on the floor asked to
   turn charge nothing, while the rate loop alone charges its roll and pitch
   integrals to their limits; take-off at the first step above the weight, not
   at exactly the weight; a take-off after 1 s on the floor is the one a fresh
   pilot flies from that state, bit for bit; in the air it is `RateController`
   bit for bit; a pilot declared landed with charged integrals starts from a
   clean loop; it never lands by itself; eight drones on the floor and in the air
   taking off at different moments, each within 1e-9 of the reference and landed
   at the same steps; alone or in a batch bit for bit; reset per drone; in the
   batch loop a drone at 90 % of its weight stays on its gear without a crash;
   hops of 0.2 mm and 9.9 mm are not take-offs, one of 10.1 mm and back is a
   floor crash (reference and batch monitors). Checked by breaking the code (7
   mistakes: no clearance, a reset left out before or after the update in either
   pilot, the take-off at 90 % of the weight, at exactly the weight); three
   survived the first tests and each got a test (the reset after the update is
   only visible in the integrals right after the call; the reset before only in a
   pilot declared landed with charged integrals; the threshold only at exactly the
   weight).
3. ✅ **Action and observation** (`picadero/spaces.py`: `BoxSpace`,
   `ActionLimits`, `autopilot_envelope`, `opening_points`, `Observer`): the action
   is four numbers in [-1, 1] (clipped) mapped to collective thrust and body
   rates, by default inside the autopilot's own envelope (thrust 10-90 % of the
   maximum, 2.83-25.44 N for the Iris; rates 3.5 / 3.5 / 1.5 rad/s), so the
   comparison with the baseline measures the pilot, not the limits; `actions` is
   the inverse, for a classical controller flying through the same interface. The
   observation (43 numbers with two gates ahead), in body axes: velocity, attitude
   matrix row by row, body rates, four points on the edge of each of the next two
   openings (a rectangle's corners, the square inscribed in a circle; top left,
   top right, bottom right, bottom left), the last gate repeated where the course
   runs out, and the previous action; SI units, float64 here and float32 at the
   environment's interface. Tests: spaces (shape, limits, contains, seeded
   samples, read-only, bad limits); actions by hand, clipped, inverse, the Iris
   envelope (hover inside it); every opening's points by hand (gate turned 30°,
   circle) and on the edge of the opening in the right order; observations by
   hand nose North and nose East; the attitude part is the rotation matrix; for
   200 random attitudes the body offsets rotate back to the NED points; targets
   repeat the last gate; many drones equal to one by one bit for bit. Checked by
   breaking the code (6 mistakes: the gate's u axis, R for R^T in the velocity and
   in the offsets, wrapping instead of repeating the last gate, R^T in the
   attitude part, the thrust mapping); each made a test fail.
4. ✅ **Reward and end of an episode** (`picadero/reward.py`: `RewardWeights`,
   `RewardTerms`, `Reward`, `episode_end`): per step of the physics, progress (the
   metres closer to the centre of the gate targeted at the start of the step, so
   crossing it gives no jump), a bonus per gate crossed and a penalty for a crash;
   starting weights 1 per metre, 1 per gate, 5 per crash (to be tuned in phase
   11). Terminated by a crash or the finish, truncated by the time limit. Tests: a
   straight lap of three gates 5 m apart, sampled every 0.1 m, gives 0.1 m of
   progress at every step (crossing steps included), 14 m in all and three
   bonuses at the crossing steps; through a gate backwards: no bonus and the
   progress back to zero; into a wall: the penalty once and nothing afterwards;
   the weights scale the terms; the gate guidance's lap of the first course adds
   up gate by gate to the distances between where the drone started flying to
   each gate and where it was just after crossing it (17.29 m, against 17.93 m
   from the start through the four centres); drones not flying at the start of a
   step get nothing; many drones equal to one by one; bad weights rejected.
   Checked by breaking the code (4 mistakes); a crash penalty not masked for the
   drones already ended survived the first tests and got its own.
5. ✅ **The environment** (`picadero/env.py`: `CourseEnv`;
   `examples/env_random.py`): n drones of one profile on one course, each its own
   episode (one lap from standing on the floor, pilot landed), `reset(seed)` and
   `step(action)` with Gymnasium's shape; the policy acts every `action_repeat`
   = 2 physics steps (50 Hz), the reward of an environment step is the sum over
   its physics steps; a drone whose episode ends is restarted in the same step
   (same-step autoreset: its last observation, status, lap time, return and
   length are in `info`); observations float32, rewards float64. Tests: the reset
   observation; one row per drone; least thrust stands on the floor for the whole
   time limit and is truncated, not a crash, with no reward; three scripted
   episodes against the reference engine (`Multirotor`, `RatePilot`, the course's
   referee, the reward recomputed from its states): every state within 1e-9, the
   same rewards, the same crash and final observation; a drone alone or among
   four (with restarts inside the batch) bit for bit; a crashed drone restarts
   standing landed, flies its next episode as a fresh environment's first bit for
   bit and its neighbour is not disturbed; a time limit of 0.5 s truncates at the
   25th step; seeds repeat; `action_repeat` = 1 with each action twice is the
   same flight and the same reward; the previous action in the observation,
   clipped; bad input rejected. Checked by breaking the code (6 mistakes): the
   reward of the last physics step only and the previous action not cleared on a
   restart failed; the pilot not set back to landed survived (the scripts took off
   at once) and got its own test; the loop not reset and the crash not masked are
   equivalent (a landed pilot resets its loop; the reward masks by itself); the
   target gate read after the step survived because no script crosses a gate: the
   lap flown through the environment in step 6 checks it. Random actions
   (64 drones, 10 s): every episode a crash after 0.84 s on average, return -5.0
   +- 0.5. Speed with random actions and restarts (Claude's workspace):
   ~210 drone-steps/s at n = 1, ~9 700 at 64, ~28 600 at 256, ~47 800 at 1 024
   (each is two physics steps: ~960 times real time at 1 024 drones); on the
   author's computer 32 475 at 1 024 (~650 times real time; table in the
   decision log).
6. ✅ **Classical baseline** (`picadero/baseline.py`: `BaselineSettings`,
   `GatePath`, `PathGuidance`, `BaselinePilot`, `baseline_flight`,
   `fly_baseline`, `sweep`; `examples/baseline_course.py`): the velocity
   autopilot at 100 Hz along a path through the gate centres (above the start,
   then entry, centre and exit `approach` metres along each gate's heading),
   followed by pure pursuit (the closest point searched a few segments ahead and
   never going back; the command aims at the point `lookahead` metres further on,
   which is the position loop of loose end 10 and the look-ahead of loose end 28)
   at a planned speed (cruise on straights; through a corner of angle theta, cut
   by an arc of radius lookahead / tan(theta / 2), at most sqrt(lateral_accel R);
   braking towards it at most braking_accel); straight up first to 0.5 m. Every
   setting is one value per drone, so `sweep` flies a grid of them at once (432
   settings x 5 drones: each with four copies whose settings are changed by up to
   +-2 %, seeded) and keeps the fastest lap that finishes robustly (every copy
   finishes and none comes within 5 cm of a wall, an obstacle or a frame). The
   first course: 135 of 432 settings finish, 54 robustly; the best (approach 2 m,
   cruise 5 m/s, lateral 8 m/s^2, braking 5 m/s^2, lookahead 3 m) finishes in
   **6.773 s, the time to beat** (straight at each centre: 8.81 s), top speed
   4.6 m/s, 6.8 cm from the nearest frame or obstacle. Tests: the path by hand
   (gate turned 30°, no turn at the centres), points along it and past its ends,
   the closest point searched only a few segments ahead; the speed plan by hand
   around a right-angle corner; straight up first, progress never going back
   (also when the drone is pushed back); the best lap (regression 6.773 +- 0.02 s,
   > 5 cm clear); the batch lap equal to the reference engine's (the same
   guidance driving `Autopilot`: every state within 1e-9, the same lap time);
   drones with different settings fly as alone; the baseline flown through the
   environment's actions (its velocity and attitude loops at 50 Hz giving thrust
   and rates inside the action envelope) finishes in 6.76 s, so the envelope
   allows a winning lap; at 100 Hz its return is the progress gate by gate plus
   four bonuses (1e-9), which also checks that the environment reads the target
   gate before the step (step 5's surviving mistake); the sweep keeps the robust
   setting and rejects 20 m/s^2 in the corners, and fails loudly when nothing
   finishes. Checked by breaking the code (7 mistakes); progress allowed to go
   back survived (the lap never pushes it back) and got its own test. Measured on
   the way: the fastest setting without the robustness test (6.48 s) cleared a
   frame by 6 mm and crashed in 7 of 33 copies changed by 2 %; the robust one
   finished all 65 such copies and 64 of 65 changed by 5 %. The sweep takes ~30 s
   in Claude's workspace.
7. ✅ **Close the phase**: this document and the README.

**Phase 11 — done.** The Iris learned to fly the first course with
reinforcement learning: PPO written in NumPy (`jineta/doma`, checked against the
LQR optimum of a double integrator), an adapter to Gymnasium, a time penalty and
a 5 cm safety margin found by measurement, and two-stage training. Its policy
(trained on the author's computer) flies the first course in 3.235 s against
the baseline's 6.773 s, 13 cm from everything at the closest, its lap replayed
exactly by the reference engine. Random
courses with gates and obstacles, the surroundings in the observation and
training on many courses at once are built and tested; a first training on them
(23 M steps) is not yet a pilot for any course (loose end 40). Tests: 836 (with
Gymnasium), ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Decided with the author: the learning algorithm is
written in NumPy in a new package `jineta/doma/` (the *doma* is where a horse is
trained), because Claude's workspace has no PyTorch, Gymnasium or
Stable-Baselines3 and cannot install them, and every step must run and be tested
before it is handed over; the environment is also given to Gymnasium through a
thin adapter (an optional dependency), checked with Gymnasium's own checker on
the author's computer. The randomised courses have gates and obstacles, so the
observation grows the surroundings (loose end 33). The action envelope stays the
autopilot's (loose end 36), so the comparison with the baseline measures the
pilot. A prototype of PPO in NumPy, measured before planning (Claude's
workspace, 256 drones, 20 minutes): ~14 000 samples/s (the environment ~2/3 of
the time, the update ~1/3); after ~9 M steps it crossed gates and finished a few
laps (15.2 s), then settled on passing some gates and hovering until the time
limit: with the starting reward, hovering without a crash pays more than
risking the next gate (loose end 38).
1. ✅ **Adapter to Gymnasium** (loose end 34; `picadero/gymnasium_adapter.py`:
   `CourseGymEnv`, `CourseVectorEnv`, `to_box`): one drone as a `gymnasium.Env`
   (its last observation returned when an episode ends) and n drones as a
   `VectorEnv` with same-step autoreset (`final_obs`, `final_info` and their
   masks, Gymnasium's vector format). Tests (skipped without Gymnasium): it passes
   Gymnasium's `check_env`; spaces; one and n drones fly exactly as `CourseEnv`
   (bit for bit, final observations included); the same observations, rewards,
   ends, final observations and final infos as Gymnasium's own `SyncVectorEnv`
   over copies of `CourseGymEnv`; the baseline flown through it finishes and its
   info has the lap time. Checked by breaking the code (3 mistakes: the restarted
   observation returned at the end, no `super().reset(seed)`, the wrong final
   observations); each made a test fail.
2. ✅ **Neural network in NumPy** (`doma/network.py`: `MLP`, `Adam`,
   `orthogonal`, `clip_by_global_norm`, `save_arrays`, `load_arrays`):
   multilayer perceptron with tanh, backpropagation by hand, orthogonal initial
   weights (gain sqrt(2) in hidden layers), Adam with its bias correction,
   clipping by global norm, saving to .npz. Tests: the forward pass by hand;
   gradients against central differences on three shapes (1e-6); the initial
   weights orthonormal and repeatable; Adam three steps by hand (1e-15) and its
   first step the learning rate whatever the gradient; sin(x) on [-pi, pi]
   learned to an RMS error below 0.02; clipping; a network and its optimiser
   saved, loaded and stepped on bit for bit; a row alone or in a batch of 2048
   to 1e-13 (the plan said bit for bit: NumPy's matrix product adds in another
   order for other sizes, see the decision log); bad input. Checked by breaking
   the code (4 mistakes: tanh's slope, no bias correction, mean for sum in the
   bias gradient, the input gradient of the first layer); the last is
   equivalent (that gradient is never used).
3. ✅ **Gaussian policy and observation normaliser** (loose end 35;
   `doma/policy.py`: `RunningNormalizer`, `gaussian_log_prob`,
   `gaussian_log_prob_gradients`, `gaussian_entropy`, `GaussianPolicy`,
   `Agent`): the network gives the mean action, the spread (one log standard
   deviation per action number, the same for every observation) is learned; the
   observations are scaled by their running mean and variance (combined exactly,
   Chan et al.) and clipped to +-10; the `Agent` (normaliser, policy, critic)
   acts with the mean and is saved to one .npz. Tests: log-probability and
   entropy against `scipy.stats` (1e-12); their gradients against central
   differences; 100 000 samples with the policy's mean and spread, their average
   -log-probability the entropy; a new policy starts near zero; the normaliser
   fed in seven pieces equals the mean and variance of all the data (1e-12), and
   epsilon's effect on a tiny variance as computed; clipping; an agent saved and
   loaded acts bit for bit. Checked by breaking the code (4 mistakes: the
   log-probability without log sigma, the log sigma gradient without -1, the
   variances combined without the means' difference, acting without the
   normaliser); each made a test fail.
4. ✅ **PPO** (`doma/ppo.py`: `PPOSettings`, `gae`, `Rollout`, `Episodes`,
   `PPO` with `collect`, `update`, `learn`): experience from any environment with
   `CourseEnv`'s shape (same-step restarts; after a truncation the critic's value
   of the episode's last observation, after a termination nothing), advantages
   by GAE, the clipped objective, the critic's squared error, advantages
   normalised per minibatch, gradients clipped by global norm (0.5), the
   learning rate falling linearly to zero, the normaliser frozen during a
   rollout and updated after it; diagnostics (approximate KL, clipped fraction,
   explained variance, entropy, spread). Tests: GAE by hand, with lambda = 1 the
   Monte Carlo return minus the value, with lambda = 0 one step, cut at an
   episode's end (truncated and terminated); the experience of a scripted
   environment completed as each step ended; a continuous bandit's best action
   learned (RMS error < 0.03); the double integrator's optimal regulator: every
   episode cut after 8 steps, the learned feedback within 5 % of the discounted
   LQR gain of the Riccati equation (measured 1.6 %: [1.740, 1.769] against
   [1.723, 1.742]); the same seed the same training bit for bit; the learning
   rate schedule and the diagnostics; a short training on the first course.
   Checked by breaking the code (6 mistakes: truncations treated as ends (the
   regulator's gain falls to about a third), GAE not cut at ends, the clipped
   objective's gradient mask inverted, terminated steps given the next value,
   the probability ratio inverted, log_std never learned); each made a test
   fail. The experience test was added when it showed that no learning test
   had a terminated episode with gamma > 0.
5. ✅ **The Iris learns the first course** (`picadero/training.py`: `fly`,
   `evaluate`, `Evaluation`, `run_training`, `train`, `TRAINING_WEIGHTS`,
   `TRAINING_MARGIN`; `RewardWeights.time`; `CourseEnv(margin=...)` and
   `info["final_state"]`; `examples/train_course.py`,
   `examples/policy_course.py`; `policies/first_course.npz`): the reward gets a
   time term (a penalty per second of flight), the environment a safety margin
   (every hitbox sphere that much larger: coming that close to anything is a
   crash); training writes a log (CSV) and keeps the best agent (the fastest lap
   of the mean action that keeps the margin); an agent is measured by its
   deterministic lap (status, time, closest approach) and by the success rate of
   laps flown with its own noise. Five reward experiments (decision log) gave
   the recipe: progress 1, gate 1, crash 5, time 0.25 per second; 20 M steps
   without the margin, then 10 M with 5 cm, starting from the first stage's best
   agent (256 drones, ~45 minutes in Claude's workspace). **The policy flies the
   first course in 4.325 s (the baseline 6.773 s: 36 % faster), never closer
   than 15.8 cm to anything; 97 % of 256 laps flown with its noise finish (4.35 s
   on average); its actions replayed in the reference engine give the same lap
   (4.3247 s).** Tests: the time term counts the seconds flown while the lap goes
   on and nothing after; the baseline flown through `fly` (lap, gates,
   clearance, the recorded states ending where the lap ended, not where the
   drone was put back); drones standing (time out, no gate) and climbing into
   the ceiling (crash); the evaluation repeated by its seed; which evaluation is
   better (a lap that keeps the margin beats a faster one that does not); a
   short training writes its log and agents and is repeated by its seed; the
   margin turns the baseline's closest pass into a crash and a slightly smaller
   one does not; the saved policy finishes in 4.325 +- 0.05 s, more than 2 s
   faster than the baseline, more than 5 cm from everything, and the reference
   engine gives the same lap (1e-6). Checked by breaking the code (4 mistakes:
   the time penalty after the lap's end, the margin not applied, the final
   state taken after the restart, the margin ignored when choosing the best);
   each made a test fail. **After the phase, the author ran the same recipe on
   his computer (72.7 minutes): 3.235 s, 13.0 cm from everything at the
   closest, every one of 256 noisy laps finished (3.26 s on average); the
   reference engine gives the same lap (3.2346 s).** That policy replaced this
   one in `policies/first_course.npz` (decision log); the regression test is
   now 3.235 +- 0.05 s.
6. ✅ **Surroundings and randomised courses** (loose ends 33 and 30;
   `spaces.Surroundings`, `closest_points`, `CourseEnv(nearest=...)`;
   `picadero/courses.py`: `CourseRanges`, `random_course`, `CourseSetEnv`;
   `training.evaluate_courses`, `train_random`; `examples/train_random.py`):
   the observation can include the nearest surfaces (the room's six faces,
   every obstacle and frame; the vector to each closest point, in body axes,
   nearest first; 4 of them: 12 more numbers); random courses with 3 to 6 gates
   (in practice mostly 3 and 4: longer ones rarely fit the room) and 1 to 4
   obstacles beside the path, every one flyable along the baseline's path;
   training on k courses at once, n drones each, each course replaced by a new
   one in turn (its drones' episodes truncated); the best agent chosen on 8
   validation courses (seed 1000), measured on 20 test courses (seed 2000)
   against the baseline swept on each (a smaller grid, ~10 s a course: it
   finishes all 20, 6.29 s on average). Tests: closest points by hand (box face,
   edge and corner by 3-4-5; column; torus); the room's faces and the nearest
   first, nose North and East; an obstacle among them; the observation with
   surroundings keeps the old part and gives each drone the same alone or in a
   batch; 200 random courses keep their promises; a seed repeats a course; a
   cautious baseline (2.5 m/s) finishes six of them; many courses fly as their
   own environments until renewed, then truncated with their last observation;
   seeds repeat; a short training on random courses. Checked by breaking the
   code (5 mistakes: the surfaces left in NED axes, the farthest first, the
   closest point on the wrong side, a renewal without truncation, obstacles
   not kept off the path); each made a test fail. **Result: not yet a pilot
   that flies any course.** Trained here 23 M steps (2 courses of 128 drones at
   a time, the time penalty, no margin; ~70 minutes): the best agent on the
   validation courses (1 of 8 finished, at 15 M steps) finishes 0 of the 20 test
   courses (18 of their 68 gates); the last one 1 of 20 (4.61 s where the
   baseline flies 3.94 s), 27 gates. The return swung from update to update
   (only 2 courses per update), and late in the run episodes grew long with few
   crashes: the waiting habit again, this time until the course is renewed. The
   longer training on the author's computer, with 8 courses per update, is loose
   end 40.
7. ✅ **Close the phase**: this document and the README.

**Phase 12 — done.** Realism for the real drone: training on every core
(processes), the motor lag (rotor speeds in the state), the ground effect, a
motion-capture lab's sensors with an onboard estimator, the latency of the
commands, drones drawn anew every episode (each equal to the reference engine
with its own numbers), and a stop after the finish; every effect off by
default, so everything of before is unchanged bit for bit, and each measured
on the phase 11 policy (it is fragile: 10 % of drawn drones). A first training
in the randomised lab doubled that in 8 M steps; the stop was not learned here;
the long trainings are the author's (loose end 45). Changed from the plan with
the author's knowledge: no ceiling effect (loose end 44). Tests: 911 (with
Gymnasium), ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Measured before planning (a throwaway prototype,
Claude's workspace): the phase 11 policy still finishes the first course with
the Iris's motor lag alone (3.27 s) or with 20 ms between what it sees and what
it commands alone (3.45 s), but crashes at the first gate with both, and with
40 ms of latency. Decided with the author:
- every effect can be switched on and is off by default, so the engine and the
  phase 11 policy give the same numbers bit for bit, and each step measures how
  much worse the phase 11 policy flies with its effect;
- sensors "B light": the policy sees what an onboard estimate would give, built
  from simulated sensors (a motion-capture system for position and attitude, the
  gyroscope for the body rates) and a Kalman filter for the velocity, with the
  latency to the motors; not a full EKF (the real one, PX4's EKF2, comes with
  PX4 software-in-the-loop in phase 14);
- the real drone is assumed to be positioned by motion capture (the usual lab
  setup; not decided yet, to be confirmed in phase 14: onboard vision would
  have other errors);
- no battery model in this phase: its effect (less thrust as the voltage falls)
  is covered by randomising the thrust, and a battery is modelled in phase 14
  from the real vehicle's data;
- the drone must be under control after the last gate (loose end 39) in this
  phase;
- the long trainings are run on the author's computer (8 cores); Claude's
  workspace runs short ones to check that everything works.

1. ✅ **Training on several processes** (loose end 21; `picadero/parallel.py`:
   `ParallelEnv`, `SerialEnv`, `make_parallel`, `CourseEnvPart`,
   `CourseSetEnvPart`, `worker_seed`, `WorkerError`; `train(..., workers)`,
   `train_random(..., workers)`; `--workers` in `examples.train_course` and
   `examples.train_random`; `examples/parallel_speed.py`): the environment
   split into parts, each in its own process (started with "spawn", the way
   Windows has), stepped at the same time and joined as one environment with
   all the drones; the learning stays in the main process. Tests: two workers of
   three drones give the same observations, rewards, ends and infos as one
   environment of six, bit for bit, restarts included; random courses in two
   workers as the same parts in one process (each part its own seed); a failure
   while building a part or in a step reaches the main process with its
   traceback, and the workers stop; a short training gives the same log with one
   worker and with two. Speed (Claude's workspace, 2 cores, 512 drones): one
   process ~30 000 steps/s, two workers of 256 ~33 000-35 000; two separate
   processes of 256 give 35 400 together, so the pipes cost nothing measurable
   and the gain is limited by batch size (a batch of 256 is less efficient per
   drone than one of 512). On the author's computer, 8 workers of 128 drones are
   estimated at ~3x one process of 1 024 (not measured: `python -m
   examples.parallel_speed`).
2. ✅ **Motor lag** (loose end 5; `jinete.multirotor.motor_derivative`,
   `Multirotor(..., motor_lag=True)`, `state_size`, `initial_state`,
   `rotor_speeds`; the same in `BatchMultirotor`; `MultirotorParams.
   motor_time_constant_up` / `_down`, the Iris's 12.5 / 25 ms from
   `iris.sdf.jinja`; `picadero/realism.py`: `Realism(motor_lag)`,
   `CourseEnv(realism=...)`; `examples/realism_policy.py`): each rotor's speed
   follows its command (clipped) as a first order, (command - speed) / tau, tau
   up while the command is above the speed and down otherwise (PX4's Gazebo
   motor model); with the lag the rotor speeds are part of the state, after the
   body's 13 elements (17 for the Iris), integrated by RK4 with the rest, and
   the forces use them. Without it, the state and every number are as before.
   Tests: the derivative by hand (up, down, both clips); a step of the command
   is the exact discrete solution of RK4 for every rotor (1e-9 rad/s) and within
   0.3 % of the continuous exponential speeding up (dt / tau = 0.8) and 0.02 %
   slowing down; after 0.1 s what is left is R(-0.8)^10 up and R(-0.4)^10 down;
   hover with the rotors at hover speed is an equilibrium (1e-12, 10 s within
   1e-9); the forces are those of instant motors at the state's speeds, bit for
   bit, whatever the command; without the lag the state is 13 and the command is
   used, clipped; 300 drones' derivatives (17 each) against the reference
   (1e-12); an episode of the environment with the lag against the reference
   engine with it (every state within 1e-9, rewards, end); the rate loop stays
   stable (a 2 rad/s roll-rate step overshoots 10 % with the lag, 5 % without,
   and both settle); a lag without time constants rejected. Checked by breaking
   the code (5 mistakes: the time constants swapped, the forces from the command
   in either engine, the command not clipped, the environment ignoring the
   switch); each made a test fail. **The phase 11 policy with the lag**:
   finishes in 3.276 s (3.235 s without), 8.7 cm from everything at the closest
   (13.0 cm), every one of 64 noisy laps finished.
3. ✅ **Ground effect** (loose end 7; `jinete/proximity.py`: `GroundEffect`,
   `ground_effect_factor`; `Multirotor(..., ground_effect=...)` and the batch;
   `MultirotorParams.propeller_radius`, the Iris's 0.128 m; `Realism(
   ground_effect)`). Changed from the plan with the author's knowledge: the
   ceiling effect is left out (loose end 44). Each rotor's thrust multiplied by
   Cheeseman and Bennett's factor 1 / (1 - (R / 4z)^2 / (1 + (V / v_i)^2)),
   z the height of its hub above the floor (not below R / 2: at most 4/3), V the
   airspeed of the hub along the disc, v_i the induced velocity of its thrust
   free of the floor; the reaction torques left as they are free of the floor.
   Tests: the factor by hand (16/15 at z = R, 64/63 at 2R, 256/255 at 4R, 4/3
   at and below R / 2, 32/31 at V = v_i, 1 without thrust, within 1.1e-5 of 1 at
   10 m); rotors lifting 90 % of the weight hold the Iris where their factor is
   1 / 0.9 (hubs 10.1 cm up; 1e-12), it sinks above and rises below; flying at
   6 m/s 10 cm up it feels less than standing still; rolled or pitched 10° at
   15 cm up, the low rotors' extra thrust levels it (no such moment free of the
   floor) and the yaw moment is unchanged; 300 drones' derivatives against the
   reference with and without the motor lag (1e-12; over 50 of them feel it);
   with the rotors stopped every force as without it, bit for bit; an episode
   with the ground effect and the lag against the reference engine (1e-9).
   Checked by breaking the code (7 mistakes: 2z for 4z, the reaction torque
   scaled in either engine, the hub height from the wrong column of R or from
   the centre of mass, the forward speed ignored, the height's sign); each made
   a test fail. **The phase 11 policy with it**: 3.26 s, 21.8 cm from everything
   at the closest; with the motor lag too, 3.33 s and 20.0 cm; every noisy lap
   finished.
4. ✅ **Sensors and estimator** (`atalaya/estimator.py`: `Sensors`,
   `MOCAP_LAB`, `specific_force`, `BatchEstimator`;
   `escuadron.quaternion.from_rotation_vector`): every physics step, motion
   capture (position and attitude with white noise, reaching the estimator
   `mocap_delay` later; the cameras run faster than 100 Hz, so a frame every
   step), gyroscope and accelerometer (white noise of the given density,
   N / sqrt(dt) per sample, plus a bias drawn per episode; the accelerometer
   measures R^T (a - g) with the step's mean acceleration). The estimator, as
   PX4's EKF2 in a simpler form: a Kalman filter for position and velocity at
   the delayed horizon (predict with the accelerometer rotated by the frame's
   attitude, update with the frame's position; Kalata's steady-state gain),
   then an output predictor that carries it to now with the IMU samples since
   (attitude by the mean gyroscope rate of each step, then velocity and
   position); attitude from the frames, rates from the latest gyroscope sample.
   The estimate is a state (n, 13) in the rigid body's layout. `MOCAP_LAB`:
   PX4 SITL's IMU noise (gyroscope 0.05 deg/s/sqrt(Hz), accelerometer
   0.65 mg/sqrt(Hz)), OptiTrack PrimeX 13 (+-0.20 mm, rotational errors below
   0.5 deg, both taken as two standard deviations: 0.1 mm, 0.25 deg), no
   biases, 20 ms to the estimator (chosen). Tests: the specific force by hand
   (1 g up at rest, nothing in free fall, a turned drone accelerating); rotation
   vectors to quaternions against the reference and back; perfect sensors
   without delay give the true state along the phase 11 policy's lap (position
   and rates exactly, velocity 1e-12, attitude 1e-14); with 20 ms of delay the
   predictor keeps it within 0.1 mm, 0.1 mm/s and 0.015° (the delayed frame
   alone is up to 17 cm behind); a frame arrives exactly `delay` steps later;
   2000 still drones with the lab's sensors: gyroscope spread N / sqrt(dt),
   attitude 0.25°, position and velocity the fixed-gain filter's steady-state
   covariance (sideways with the attitude's leak of gravity, vertically
   without), each within 5 %, and sideways the gain is the Kalman filter's
   optimum (1e-6); along the lap the lab's errors stay within 1 mm, 3 cm/s,
   1.5° and 0.05 rad/s (measured 0.43 mm, 1.2 cm/s, 1.1°, 0.041 rad/s); biases
   per drone, constant in an episode, drawn again on a restart of only the
   restarted drones; a restart puts a drone at rest and leaves the others;
   seeds repeat. Checked by breaking the code (8 mistakes: the horizon one step
   off, the end rate instead of the step's mean, R for R^T in the specific
   force, the noise times sqrt(dt), the bias left out of the gyroscope or never
   drawn, the velocity gain without 1 / dt, the gravity leak left out of the
   gain); the last survived the first tests (the spreads were checked against
   the filter's own gain) and got its own (the gain is the optimum). **What it
   says**: with motion capture the estimate is very good (sub-millimetre,
   ~1 cm/s, ~0.25°, ~0.01 rad/s): the latency to the motors, not the noise, is
   what the policy will feel (step 5).
5. ✅ **The policy sees the estimate, with latency** (`Realism(sensors,
   latency)`, `LAB`; `CourseEnv.estimator`, `delay`; `fly(..., seed)`): with
   sensors the observation is built from each drone's onboard estimate (the
   observer reads it as it reads a true state); with a latency every command
   reaches the rate loop that many physics steps late (a ring of commands on
   their way, zero thrust and rates at the start of an episode, cleared when a
   drone restarts); the reward and the referee judge the true flight. `LAB`:
   motor lag, ground effect, `MOCAP_LAB` sensors and 20 ms of latency (chosen:
   no open measurement of a companion computer's latency to PX4's rate loop was
   found). `fly` resets its environment with a seed (0), so a lap with sensors
   repeats. Tests: 30 ms of latency (an action arriving in the middle of the
   next one's two steps), and 20 ms with the motor lag, against the reference
   engine whose commands arrive that late (every state within 1e-9, the same
   end); a crashed drone restarts with nothing on its way (its next episode a
   fresh environment's first, bit for bit; its neighbour as if alone); perfect
   sensors give the same flight bit for bit and the same observations to
   float32 rounding; with the lab's sensors the observation is the observer's
   view of the estimate (not of the truth, within 0.1 of it), repeats with the
   seed and changes with another, and a restarted drone's estimate starts at its
   start. Checked by breaking the code (5 mistakes: the commands on their way
   not cleared on a restart, the new command applied at once, the observation
   from the true state, the estimator not reset, the ring advanced twice); each
   made a test fail. **The phase 11 policy** (`python -m
   examples.realism_policy`; mean action, and 64 laps with its noise):

   | effect | lap | closest | noisy laps finished |
   |---|---|---|---|
   | none | 3.23 s | 13.0 cm | 100 % |
   | motor lag | 3.28 s | 8.7 cm | 100 % |
   | ground effect | 3.26 s | 21.8 cm | 100 % |
   | sensors | 3.23 s | 13.4 cm | 100 % |
   | latency 20 ms | 3.39 s | 5.8 cm | 100 % |
   | latency 30 ms | 3.43 s | 1.2 cm | 69 % |
   | latency 40 ms | crash | | 0 % |
   | motor lag + 20 ms | crash | | 0 % |
   | all of `LAB` | 3.44 s | 9.6 cm | 100 % |

   The latency is what hurts; the result of a combination is not the sum of its
   parts (the ground effect's extra thrust at the take-off happens to save the
   lap that the lag and the latency together crash): a policy trained without
   them flies on a knife's edge.
6. ✅ **Parameters per drone and domain randomisation** (half of loose end
   30; `BatchMultirotor.set_parameters`, `drone_params`, `per_drone`,
   `PER_DRONE`; `BatchRigidBody.set_bodies`; `jinete.multirotor.
   lag_derivative`; `picadero/randomization.py`: `Randomization`, `NONE`;
   `Realism(randomization)`, `RANDOMISED_LAB`; `CourseEnv.delays`, `ring`):
   every drone of a batch can have its own mass, inertia, thrust and moment
   constants, maximum rotor speed, rotor and body drag and motor time constants
   (arrays with one value per drone from the first `set_parameters`; the
   rotors' places, the gear and the propeller radius stay the profile's), and
   drone i flies as `Multirotor(drone_params(i))`; the controller keeps the
   profile's numbers. `Randomization` draws them at every restart as factors on
   the profile's (mass 0.9-1.1, inertia 0.8-1.2 with one factor for the whole
   tensor, thrust coefficient 0.9-1.1, maximum rotor speed 0.85-1.0 (the
   battery), moment constant 0.8-1.2, rotor and body drag and motor time
   constants 0.5-2 drawn in their logarithm) and each drone's latency (0-40 ms;
   the ring of commands is as long as the longest). Tests: 300 drawn drones'
   derivatives (lag, ground effect, contact) against the reference with each
   one's numbers (1e-12); the profile's numbers given one by one change no
   force, bit for bit; a drone with its own numbers alone or in a batch bit
   for bit; draws inside their ranges (the inertia still physical, the log
   ranges with as many halvings as doublings, one factor for both time
   constants), repeated by the seed, and no randomisation gives the profile
   exactly; an environment with single-point ranges is the environment of
   before bit for bit, restarts included; a drawn drone's episode (lag, ground
   effect, drawn numbers and latency) against the reference engine flying that
   drone with a controller that keeps the profile's numbers (1e-9, two seeds);
   a restart draws only the restarted drone anew; 200 drones draw every latency
   from 0 to 4 steps; bad numbers rejected (including an inertia that breaks the
   triangle inequality). Checked by breaking the code (7 mistakes: the yaw from
   the profile's moment constant, the profile's rotor drag, the mean mass for
   every drone, the inverse inertia not updated, the latency not drawn, the log
   ranges drawn uniformly, the profile's maximum rotor speed in the lag); the
   latency survived the first tests (the reference read the environment's own
   delay) and got its own. **The phase 11 policy on drawn drones** (256 drones,
   mean action): 9 % finish with drawn numbers and latency, 6 % in the
   randomised lab (with the motor lag, the ground effect and the sensors).
7. ✅ **Under control after the last gate** (loose end 39;
   `picadero/finish.py`: `StopAfterFinish`; `CourseEnv(stop=...)`,
   `stopping`, `outcome`; `RewardWeights.stop`; `Observer(finish_flag)`;
   `BatchFlight.step(controller, also)`): with a stop rule the episode goes on
   past the last gate until the drone is stopped and level (speed below
   0.5 m/s, tilt below 15°, body rates below 0.5 rad/s, at one sample; a hover
   that could be handed over to a position hold), within a window (3 s);
   touching anything on the way is a crash (the monitor keeps checking the
   drones that fly on), not stopping in time a time-out. Only a stop makes a
   finish; the lap time is still the crossing. Every second after the finish
   costs the time weight, the stop pays a bonus (1, like a gate); the
   observation gets one more number, 1 once every gate is crossed. Without the
   rule nothing changes. Tests: when a drone counts as stopped (each limit on
   its own); in a long hall the baseline's path follower braking after the last
   gate stops a second later, with the same lap time and rewards up to the
   finish as without the rule, and the return differs by the bonus minus the
   seconds spent (to 1e-9); a 0.2 s window is a time-out; on the first course
   the baseline flies on into the wall 1.5 m behind the last gate: a crash, no
   lap time, and the flight after the finish is the reference engine's that
   stops only at the collision (every state within 1e-9); a stopped drone
   restarts clean beside one held on the floor; the observation has 44 numbers
   with the rule. Checked by breaking the code (7 mistakes: no collision after
   the finish, no time penalty, the outcome or the stopping not cleared on a
   restart, the flag inverted, the lap time counted at the crossing, the drones
   after the finish not flown); each made a test fail. **The phase 11 policy**
   crosses the last gate of the first course at 7.6 m/s, 2 m from the wall, and
   crashes about 0.3 s later: on this course a policy that must stop has to
   cross the last gate slower.
8. ✅ **Training with realism and measuring it** (`train(..., realism, stop,
   judged_by)`, `evaluate_drawn`, `DrawnEvaluation`, `realism_label`;
   `Agent.widened`; `picadero.baseline.BaselineAgent`;
   `RewardWeights.overrun`; `examples/train_realism.py`; `policy_course
   --lab`): a training can fly in any `Realism` and with the stop after the
   finish; when the realism draws (sensors, randomised drones) the best agent is
   the one whose mean action flies the most of `judged_by` drawn drones (seeded,
   the same drones at every evaluation), then the fastest. An agent can be
   widened for new inputs (the stop's flag) with zero weights, so it starts
   flying as before. The baseline can fly through the environment's interface
   (reading the estimate, with the latency) for a comparison in the same
   conditions. After the finish every metre flown can cost `overrun` (a dense
   hint to brake). Tests: a widened agent acts as before (1e-12) whatever the
   new input, and saves; the realism's label; the evaluation on drawn drones
   repeats by its seed (the phase 11 policy flies some of them); a short
   training in the randomised lab with the stop writes its log ("k/n" drones)
   and the agent knows what it was trained in; the baseline through the
   interface finishes in 6.76 s and repeats its lap after a restart; the
   overrun costs exactly the length flown after the finish (1e-9).
   **Measured here** (Claude's workspace, 2 cores; 256 drones; continuing the
   phase 11 policy in `RANDOMISED_LAB` with the 5 cm margin, learning rate 1e-4,
   8 M steps, ~16 minutes each; measured on 256 drawn drones it never flew):

   | | finish | lap |
   |---|---|---|
   | phase 11 policy | 10.2 % | 3.47 s |
   | continued 8 M steps, no stop | 21.9 % | 3.51 s |
   | continued 8 M steps, with the stop (overrun 1) | 0 % | |
   | classical baseline (no stop) | 53.9 % | 6.69 s |
   | classical baseline, latency alone drawn | 100 % | |

   Training in the randomised lab doubles how many drawn drones the policy flies
   in 8 M steps, but it is far from a pilot for every drone; with the stop the
   continued policy reached the last gate but never learned to stop in 8 M
   steps (crashes after the finish are all it saw: a hard exploration problem
   on a course whose last gate is 1.5 m from a wall). The braking path
   follower shows a stop is possible: at a cruise of 3 m/s it finishes and
   stops (8.34 s); at 3.5 m/s it crashes after the finish. The baseline itself
   flies only 54 % of the drawn drones, and one range explains it: drawn alone,
   the rotor drag (x 0.5-2) leaves it 61 %, every other range 100 %
   (loose end 46). A training from scratch with the stop was stopped at
   3.8 M steps (its episodes were starting to end by the time limit, the
   waiting habit of phase 11). The long trainings are the author's (loose end
   45).
9. ✅ **Close the phase**: this document and the README.

**Phase 13 — done.** A 3D viewer of recorded flights, to see a policy learn:
trainings keep their evaluations' laps (recordings) with the agents that flew
them, any saved agent can be flown again and recorded, and `tribuna`, a
package outside the engine, plays the recordings in 3D, live while a training
goes on or afterwards, with the earlier laps as fading trails and the
training's numbers in charts beside them. Changed on the way: the viewer's
axis is the steps run, stage after stage (step 6), and after the phase the
author found the PyVista window plain and slow to answer, so the viewer became
a web page drawn with three.js in a pywebview window (step 8). Tests: 956 here
(962 with Gymnasium and Node.js), ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Decided with the author:
- the viewer draws with **PyVista** (replaced by a web page in step 8, after
  the author used it; VTK; chosen by the author over three.js in
  a desktop window, which Claude recommended because it could be rendered
  and looked at in its workspace, and over matplotlib's 3D). PyVista cannot be
  installed in Claude's workspace, so the viewer is split: everything but the
  window is plain NumPy, tested everywhere; the window is a thin layer written
  against PyVista 0.49.2's source, run in the workspace against a stand-in
  with the same signatures (not in the repository), and its tests (skipped
  without PyVista) run on the author's computer;
- the long trainings of loose end 45 wait until trainings record (step 2), so
  that they can be watched;
- the plan of the phase description (section 5's item 13) as written: the
  training only writes data, the viewer only reads it.

1. ✅ **Recorded flights** (`picadero/recording.py`: `DroneShape`,
   `drone_shape`, `Lap`, `Recording`, `laps_from_flight`, `write_recording`,
   `read_recording`, `recording_files`; `campo.course.course_to_dict`;
   `fly(..., record=True)` keeps every drone's lap; the environment's info has
   each drone's lap clock and where it touched something): a recording is one
   JSON file (format in the module), written whole or not at all. Tests: the
   first course and 30 random courses written as a file's contents and read
   back (also as YAML); the phase 11 lap recorded whole (the same states as
   before, the lap clock every 0.02 s, the last sample the step that ended the
   lap, every gate crossed between the two samples where the centre of mass
   goes through its plane, the last at the lap time); a climb into the
   ceiling recorded where it touched (the hitbox's top at the ceiling, 1e-5,
   between the last two samples); six noisy laps each to its own end; a
   recording written and read back (rounded as stated; ~40 kB for two laps;
   strict JSON); a failed rename leaves no recording; only finished files are
   listed, in order; a broken file names itself; bad input. Checked by breaking
   the code (12 mistakes: the last gate not at the lap time, the end sample not
   counted, the crash point after the restart, velocity for position, the
   attitude slice, positions to the centimetre, a direct write, temporaries
   listed, yaws in radians, width and height swapped, passes read after the
   restart, the clock not copied); each made a test fail.
2. ✅ **Trainings record, and any agent can be recorded** (loose end 43;
   `evaluate`, `evaluate_drawn`, `evaluate_courses` with `record`;
   `RECORDED_LAPS`, `save_recording`, `record_agent`, `realism_from_label`;
   `run_training(..., courses, shape)`, `train(..., record=True)`,
   `train_random(..., record=True)`; `examples/record_agent.py`): every
   evaluation's laps are written with the agent that flew them. Tests: a short
   training leaves one recording and one agent per evaluation, named by the
   agent's steps, with what the log says of that evaluation, and the agent
   kept flies the recorded mean lap again (0.1 mm); the same training with and
   without recording gives the same log and agents; drawn drones recorded as
   the evaluation flew them (each drone's own closest approach); one lap per
   course on a set of courses, and every validation course recorded in a
   training on random courses; an agent flown again and recorded (phase 11's:
   3.23 s, 1 + 8 laps) and where a replay goes by default; the realism read
   back from an agent's label. Measured: recording costs nothing measurable
   (an evaluation of the first course 1.80 s without, 1.83 s with), writing
   takes ~20 ms, a recording of 9 laps of 3.2 s is ~100 kB. Checked by breaking
   the code (10 mistakes); the laps of other drawn drones survived the first
   tests and got their own (each drone's closest approach is its own).
3. ✅ **The viewer's parts without a window** (`tribuna/`: `geometry.py`,
   `motion.py`, `run.py`): the course and the drone as meshes (points and
   faces in VTK's flat layout), poses between samples (positions in a straight
   line, attitudes by slerp the shorter way), a run folder read as it grows
   (recordings and log; a broken file reported once and skipped; a row still
   being written left out). Tests: boxes, columns, rectangular frames (also
   turned 30°) and tori with every point on the collision surface of
   `campo` (1e-12) and faces turned outwards; the frame's bars reach its eight
   outer corners and leave the opening clear; the room's edges and floor grid;
   the drone's rotors where the profile has them; a pose matrix places the
   body as R b + p (and a rounded quaternion still gives a rotation); slerp
   turns steadily about one axis (half-way is half the rotation; -q the same);
   poses and paths between samples; a run read as it grows, two stages on one
   axis, replays and folders of recordings. Checked by breaking the code (13
   mistakes); bars too short survived the first tests (every point was still
   on the surface) and got their own (the corners).
4. ✅ **The window** (`tribuna/player.py`, `tribuna/scene.py`,
   `tribuna/__main__.py`; `geometry.sphere`, `hitbox_mesh`,
   `overview_camera`): recordings played in order, every lap of a recording at
   once on its own lap clock, a pause of 1 s, the last one again while waiting
   for a new one; drones with their attitude, their paths (blue while flying,
   then the colour of how they ended), a marker where they touched something;
   a camera over the whole room (as far as needed for its eight corners to fit
   VTK's 30° view, with a tenth to spare) or following the first drone; the
   collision spheres on demand; keys and a slider through the lap. Tests
   (player, without PyVista): order, the pause in wall time at any speed, new
   recordings, the keys, one course at a time, where every drone is (the
   crash marked only once it happened, a lap ended only at its last sample),
   the text; the camera sees every corner of three rooms. Tests of the window
   (skipped without PyVista; run here against the stand-in): actors where the
   player says, the course drawn once, new recordings read, the camera
   following a drone. Checked by breaking the code (11 mistakes in the player,
   6 in the window against the stand-in); a lap ended one sample early, a
   fixed number of courses and the course redrawn every frame survived the
   first tests and each got its own.
5. ✅ **Seeing a policy learn** (`Player.trails`, `trail_opacity`,
   `course_key`; `run.progress`; `scene.Charts`; the recordings slider): the
   first lap of each of the 10 earlier recordings on the course shown, from
   0.8 opaque (the one before) to 0.1 (ten back), coloured by how it ended,
   with a marker where it touched something; two charts: how the episodes of
   each update ended (the log's shares finished and crashed) and the lap time
   (the log's mean, and each recording's first lap), with a dashed line at the
   recording being played. Tests: opacities by age; the trails are the earlier
   recordings' first laps, the most recent first, of the same course only
   (found by its contents on a set of courses listed in another order); what
   the recordings say (shares, lap times, each course's own first lap); the
   trails drawn once per recording, faded and coloured, and the charts' data
   and ranges (against the stand-in). Checked by breaking the code (10
   mistakes); the first lap of any course survived and got its own test.
6. ✅ **Commands, and a real training watched** (`--no-record` and "watch it
   learn" in `examples.train_course`, `train_random`, `train_realism`;
   `Run.stages`, `Run.positions`; the viewer's `positions`): a short training
   here (the first course, 3 M + 0.33 M steps, 256 drones, 5.2 minutes) was
   watched while it ran (the player and the window against the stand-in,
   reading the folder every second): 6 recordings arrived while watching,
   played in order, no file read half-written. It showed that a second stage
   starts from the first stage's best agent (1.97 M steps there, the first
   stage ran 3.0 M): in the agents' steps the stages overlap, so the viewer's
   axis became the steps run, stage after stage, and the player keeps the
   run's order (stage after stage, then steps). Its folders: 20 recordings,
   2.3 MB of laps and 2.4 MB of agents. Tests: a second stage from an earlier
   agent, on the run's axis, its stages in the order they were run whatever
   their names; the charts on that axis. Checked by breaking the code (5
   mistakes); each made a test fail.
7. ✅ **Close the phase**: this document and the README.
8. ✅ **The viewer as a web page** (after the phase, asked by the author: the
   PyVista window looked plain and was slow to answer the keys and the mouse;
   `tribuna/server.py`, `tribuna/web/` with `index.html`, `style.css`,
   `viewer.js`, `playback.js` and three.js r187 in `vendor/`,
   `tribuna/__main__.py`; `geometry.triangles`, `segments`, `surface_json`,
   `lines_json`; removed: `scene.py`, `player.py`, `motion.py`,
   `geometry.pose_matrix`, `path_lines`, `run.lap_numbers`, `progress` and
   PyVista with the 17 packages it brought). A server from Python's standard
   library on 127.0.0.1 answers the page: summaries of the recordings every
   second (how each lap ended, and each course's first lap for the trails),
   a whole recording when it is played, the course and the drone as triangles
   and segments, the log. The page: the room as a doll's house (the far walls
   seen from inside), shadows from a light above (the drone's shows its
   height), the gates numbered, paths that grow behind the drones, trails,
   both charts (a click plays the recording there), buttons and sliders, the
   keys of before plus r (whole room) and p (panels); the whole room fitted in
   the space the panels leave. Tests: the page's playback in JavaScript (17,
   with node: everything the Python player's tests checked, the pose given to
   three.js turning the body into NED as the simulator's matrix does, nothing
   moving until a recording's samples arrive, the run's order changing); the
   server (13: the page's files with their kinds, nothing outside its folder,
   only the kinds of file it uses,
   every import of the page there; a run sent as it grows, also when a
   recording comes between two others; what a summary holds; a course and a
   drone as triangles; bad requests; one file and a folder not there yet; the
   window or the browser, and the server stopped). Checked by breaking the
   code (33 mistakes in the playback, 27 in the server and the start): 6
   survived the first tests; 5 got their own (an earlier recording's trail
   with the ending of another course's lap, a way out of the page's folder to
   a kind of file it serves, a kind of file it does not, each course's trail
   in a summary, `--browser`) and 1 was equivalent (a length check that the
   comparison already made: its line was removed). The page
   itself was run in headless Chrome here (screenshots; the clock moving, the
   keys, buttons, sliders and a click on a chart; a run growing while
   watched, with its second stage appearing; a recording of two courses; no
   message in the console). Not run here: pywebview's window (loose end 47).

**Phase 14 — done.** Towards the real drone, without one yet: the policy
flown through the interface a real PX4 accepts from a companion computer
(`riendas`): PX4's normalised thrust read in its source, the observation
built outside the environment, a pilot that judges the lap from the
estimate, MAVLink offboard with pymavlink, a stand-in of PX4 made of Jineta,
and PX4 itself in software-in-the-loop with SIH set up as the Iris, built and
run in Claude's workspace. The whole chain works against PX4; phase 11's
policy does not fly the course through it, because PX4's rate loop is slower
than Jineta's (measured, step 7). Changed on the way, with the author told:
the flights in SITL and their measurements were made in Claude's workspace
(step 7), and the real drone's profile, battery, ranges, latency and
positioning stay loose ends (no drone). Tests: 1039 here (with pymavlink
built from its source; 1045 with Gymnasium and Node.js), ruff clean.

Plan agreed with the author at the start of the phase (each step: tests green,
ruff clean, commit + push). Decided with the author:
- there is no real drone yet: the Iris stays the profile; the real drone's
  profile, its battery, the randomisation ranges and the real latency wait for
  one (they could only be invented now; loose ends);
- no motion-capture lab is known: the design keeps assuming motion capture,
  as in phase 12; onboard vision would have larger errors (loose end);
- PX4 software-in-the-loop with SIH (PX4's own lightweight simulator, inside
  PX4, no Gazebo), in WSL2 (Linux inside Windows 11) on the author's
  computer; Claude tries to build it in its workspace too;
- the bridge lives in a new package outside `jineta/`, `riendas` (the reins:
  how the rider tells the horse what to do); nothing in `jineta` imports it;
- MAVLink through pymavlink (pure Python, installed with pip on Windows);
  Claude's workspace cannot install it and tests with the same module
  generated from MAVLink's own message definitions;
- the training of loose end 45 is continued on the author's computer (its
  first run stopped at 3.28 M of 20 M steps, at 16 of 64 drawn drones).

1. ✅ **PX4's thrust** (`riendas/thrust.py`: `effectiveness`,
   `normalized_mix`, `mix`, `relative_thrusts`, `thrust_scale`,
   `normalized_thrust`, `thrust_newtons`, `hover_thrust`, `motor_signal`,
   `relative_thrust`): PX4 takes a normalised thrust (0..1), not newtons.
   What it means, read in PX4's source (main, commit b5f21ea): its control
   allocation (effectiveness matrix, normalised pseudo-inverse) gives every
   rotor of the Iris a relative thrust equal to the normalised thrust, so 1
   is all four rotors at full thrust (28.27 N) and the Iris hovers at 0.527;
   its motor model THR_MDL_FAC turns a relative thrust into a motor signal (0
   for a thrust proportional to the signal, as SIH's rotors; 1 for a rotor
   whose speed follows the signal, as Jineta's). Tests: the effectiveness of
   PX4's own unit tests (quadrotor X, hexarotor X); the Iris's against its
   own allocation; the mix of the square X by hand (roll and pitch +-1/sqrt 2,
   yaw +-1, thrust -1); the mix couples no axes and scales roll and pitch
   alike; a torque leaves the collective thrust; the autopilot's envelope is
   10-90 %; the motor model inverted at four factors, and Jineta's rotor is
   factor 1 exactly. Checked by breaking the code (13 mistakes); each made a
   test fail.
2. ✅ **The observation outside the environment** (`picadero.spaces.
   course_observer`, now `CourseEnv`'s; `riendas/observation.py`:
   `observer_for`, `observe`): the observation was already a pure function
   (`Observer`, phase 10); what could drift apart was how it is set up, so
   the environment and the pilot now build it with one function, and
   `observer_for` reads the agent's info (nearest surfaces, finish flag;
   lookahead 2, which no info records), refuses an agent of another named
   course or of another size, and `observe` gives one drone's row as float32,
   as the environment hands it to the policy. Tests: one drone's row is the
   environment's, bit for bit, after every step of whole episodes (phase 11's
   policy finishing and restarting; with the lab's sensors, from the
   estimate; with the finish flag; with 4 nearest surfaces on a random
   course); agents that do not fit are refused. Checked by breaking the code
   (8 mistakes): 7 made a test fail; 1 is equivalent (the order of the
   surfaces only decides exact ties of distance, and it is now one function
   for both).
3. ✅ **The pilot, without a network** (`riendas/pilot.py`: `Pilot`,
   `Command`, `Safety`, `HOLD`, `KILL`, `LAND`): a trained agent flying one
   drone from samples of its state (a time and a state, NED), whatever their
   rate. For each sample: the course's referee (`campo.referee`, the
   hitbox and the gear) judges it as it judges a simulated flight (the room
   exists only there: a "crash" is the hitbox reaching a surface in the
   estimate); a drone tilted beyond 110 deg is aborted (phase 11's lap
   reaches 84.5 deg, measured); every 0.02 s the policy acts on the sample
   (the observation of step 2, the training's envelope, PX4's normalised
   thrust of step 1), and its command holds until the next. An agent
   trained with the stop flies on after the last gate as the environment
   judges it. Samples that stop arriving (0.1 s, checked with the caller's
   clock) abort the flight; an older sample than the last is ignored (UDP
   can reorder). When the lap ends, `ending` says what the autopilot should
   do: hold (finished, time limit), kill the motors (touched something,
   upside down) or land (no samples). `lap()` gives the flight as a
   recording's lap for the viewer. Tests: the reference engine flown through
   the pilot from its true state gives the environment's lap (3.2346 s; the
   lap time within 1e-15 s and every recorded position within 1e-14 m
   here, the closest approach the same; the tests allow 1e-9 s and 1e-6 m
   for other computers), also with the stop (both crash into the north wall
   at the same moment after the finish); its commands are the envelope's,
   and the thrust PX4's; it acts every 0.02 s with samples at ~4 ms with
   jitter on another clock; a touch of the wall, the floor after take-off,
   the time limit, upside down, samples that stop, an old sample; the lap
   written and read back as a recording. Checked by breaking the code (17
   mistakes): 15 made a test fail at once; an old sample judged and the
   start counted in the closest approach survived and each got its own
   test.
4. ✅ **MAVLink offboard** (`riendas/mavlink.py`: `Link`, `OffboardFlight`,
   `OffboardError`, `state_from_odometry`, `px4_custom_mode`, `px4_modes`;
   pymavlink 2.4.49 in `requirements.txt`): the connection to PX4 (pymavlink,
   MAVLink 2, the dialect "common"; we are an onboard computer, system 255,
   component 191) and a flight over it. PX4's estimate is its ODOMETRY
   (position NED, attitude BODY -> NED, body rates; the velocity in NED or in
   body axes, turned to NED; a frame without north or a NaN refused), asked
   at 100 Hz (PX4's onboard link sends it at 30 Hz by default). A flight:
   PX4's heartbeat, the estimate, a second of setpoints (thrust 0) streamed,
   offboard mode, arming, then the lap: every sample to the pilot, each new
   command sent at once as SET_ATTITUDE_TARGET (body rates and normalised
   thrust, attitude ignored; its time_boot_ms is the time of the sample it
   answers, which PX4 ignores and a stand-in uses to measure the latency),
   the last one repeated at 50 Hz, a heartbeat a
   second; samples that stop abort the lap (the pilot's 0.1 s, on PX4's
   clock); PX4 leaving offboard mode (its failsafe, or the operator) ends it
   with nothing sent; otherwise the pilot's end: Hold (PX4's auto loiter),
   Land, or a forced disarm. PX4's modes and numbers read in its source
   (`px4_custom_mode.h`, `mavlink_receiver.cpp`, the ODOMETRY stream, the
   SITL ports in `px4-rc.mavlink`). The flight's clock and sleep are given to
   it, so the tests run a flight against a scripted PX4 on a real UDP link
   without waiting. Tests (skipped without pymavlink; in Claude's workspace
   run with pymavlink built from its source and MAVLink's definitions): the
   custom modes QGroundControl uses (offboard 393216, Hold 50593792, Land
   100925440); ODOMETRY to a state (float32 on the wire), body-axis velocity
   turned, frames and NaN refused; a whole lap of phase 11's through the
   scripted PX4 (it replays the reference engine's lap whatever it is told):
   the estimate asked at 100 Hz, a second of setpoints before offboard mode,
   offboard before arming, every one of the pilot's commands on the wire,
   each stamped with its sample (sent 1 ms after it, repeats up to 20 ms),
   PX4 sent to Hold at the finish; a crash disarms by force; silence lands;
   PX4 leaving offboard mode gets nothing; no PX4 at all is an error. Checked
   by breaking the code (18 mistakes): each made a test fail (a flight that
   never ends fails after 60 s of the scripted PX4's time instead of hanging).
   On Windows (the author's computer) the scripted PX4's connection failed
   to receive before it had sent (WinError 10022: pymavlink 2.4.49 binds only
   a listening UDP socket); `windows_safe` binds every connection's socket
   to a free port. Then the stand-in, started before the flight listens,
   died in step 5's wall-clock test on Windows: Windows reports the ICMP
   "port unreachable" that answers a send to a port nobody listens on as an
   error on the socket's next receive (WinError 10054); Python has no
   SIO_UDP_CONNRESET to turn that off, so `receive` skips that error and
   reads on (Link, the stand-in and the scripted PX4 read through it).
   Tests: a sending connection is bound and receives before it sends (on
   Linux; the failure itself is Windows'); a reset is skipped and the
   message read; resets without end give nothing.
5. ✅ **A PX4 stand-in made of Jineta** (`riendas/standin.py`: `StandIn`,
   `summary`, `python -m riendas.standin`; `riendas/__main__.py`: `python -m
   riendas`): Jineta's reference engine (the Iris on its gear, optionally
   with the motor lag and the ground effect) at 100 Hz behind a MAVLink link,
   speaking as PX4 does to a companion computer: heartbeats with PX4's modes,
   ODOMETRY at the rate asked, answers to commands. Disarmed the motors stop;
   in offboard mode the setpoints' normalised thrust (in newtons, step 1) and
   rates go to Jineta's rate loop, as in training; Hold is Jineta's velocity
   autopilot holding still, Land the same coming down at 0.7 m/s until its
   land detector disarms; offboard mode is refused without a setpoint in the
   last 0.5 s and left for Land when they stop for 1 s (PX4's COM_OF_LOSS_T).
   It is not PX4 (its rate loop is Jineta's, its estimate the true state, it
   checks nothing before arming): it checks our side of the link. It keeps
   the latency from each sample to the command that answers it (the
   command's stamp, step 4). Its time moves with `advance(dt)`: as the
   flight's sleep, a lap runs step by step as fast as the computer can;
   `run()` follows the wall clock, for `python -m riendas.standin` with
   `python -m riendas` in another window. `python -m riendas` flies an agent
   (phase 11's by default) through PX4 or the stand-in and writes the lap as
   a recording in a new folder under `runs/riendas`, for the viewer.
   Measured (Claude's workspace, two processes, wall clock): phase 11's lap
   finished in 3.235 s; a command reached the stand-in 4.1 ms after its
   sample (median; 95 % 5.3 ms, max 8.2 ms), far below the 20 ms the lab of
   phase 12 assumes; on the author's computer it is to be measured. Tests
   (skipped without pymavlink): phase 11's lap through the network step by
   step is the environment's (the lap time within 2e-7 s here: the estimate
   travels as float32), each command 1 ms after its sample, then Hold
   slows the drone in the air; with the motor lag, the environment's lap with
   the lag (3.276 s); a crash kills and the drone falls; a drone killed in
   the air falls at g (within 2 %); silence lands and disarms; offboard mode
   refused without setpoints and left for Land when they stop; ODOMETRY only
   when asked and at that rate; arming puts the loops on the ground;
   `python -m riendas` against the stand-in on the wall clock (two threads)
   flies and records the lap. Checked by breaking the code (12 mistakes): 10
   made a test fail; the motors not stopped when disarmed and the loops not
   put on the ground at arming survived and each got its own test.
6. ✅ **PX4 SITL with SIH** (`riendas/sih.py`: `sih_parameters`,
   `px4_parameters`, `parameters`, `python -m riendas.sih`;
   `riendas/frame.py`: `StartFrame`, `yaw_of`; `riendas/SITL.md`, the guide;
   `mavlink.set_parameters`, `encode_parameter`, `decode_parameter`;
   `OffboardFlight(..., spoolup, align)`; `python -m riendas --align`;
   the stand-in takes parameters and can report in another frame): PX4's SIH
   quadrotor set up as the Iris (mass, inertia, one rotor's thrust and
   torque, the mean roll and pitch arms, its linear drag as the Iris's rotor
   drag at hover, 0.559 N/(m/s), no angular damping, the mean motor lag),
   PX4's allocation (CA_ROTOR*), motor model (THR_MDL_FAC 0, as SIH's
   rotors) and hover thrust (0.527), no manual control (COM_RC_IN_MODE 4)
   and Land when the setpoints stop (COM_OBL_RC_ACT 4); all 40 sent over
   MAVLink (integers bytewise, as PX4 encodes them) and each confirmed. PX4's
   frame starts where it booted, x north: `--align` puts it on the course's
   at the first sample of the lap (a turn about the vertical and a shift;
   not for a lab whose frame is the course's). After arming, the lap waits
   1.5 s: PX4 spools its motors up for COM_SPOOLUP_TIME (1 s) and limits
   them meanwhile. **Run here** (PX4 main at b5f21ea built in Claude's
   workspace, `make px4_sitl_sih`, with its Python tools taken from their
   sources): `python -m riendas.sih` set and confirmed the 40 parameters;
   `python -m riendas --align` armed PX4 in offboard mode, flew and ended the
   lap as the pilot said; the hover thrust holds the Iris up in SIH (after a
   climb, the vertical speed decays at 0.371 /s, SIH's drag over the mass,
   0.368 /s: the thrust is the weight). Phase 11's policy did not fly the
   course through PX4: it climbed slower from 0.3 s (0.23 m up at 0.6 s
   against 0.70 m in Jineta), crossed no gate and touched the floor after
   2.62 s (step 7). Tests: SIH's numbers by hand; SIH's forces as the
   Iris's at hover, in pitch and in yaw (and the Iris's uneven arms roll it
   0.014 N m in a yaw, which SIH's one roll arm cannot), the roll within 5 %;
   PX4's allocation rebuilt from the parameters is `riendas.thrust`'s; every
   parameter exists in PX4 with the type it is sent with (PX4's
   parameters.xml); integers bytewise; the parameters set and confirmed by
   the stand-in, and one it does not have reported; the frame: the start
   onto the course's start, a turn and a shift by hand, tilt kept; through
   the stand-in reporting from another origin and heading, the aligned lap
   is the environment's and the unaligned one crashes; the lap waits for
   the spool-up. Checked by breaking the code (16 mistakes): 15 made a test
   fail; the integer parameters' list survived (the stand-in took a float
   for an integer) and got its own test against PX4's declaration.
7. ✅ **Flights in SITL and measurements** (`riendas/steps.py`:
   `step_metrics`, `fly_steps`, `StepResponse`, `python -m riendas.steps`;
   run in Claude's workspace against PX4 built there, changed from the plan,
   which gave them to the author's computer; loose end 45's policy is still
   training there). Phase 11's lap: through the stand-in (Jineta's rate loop
   behind MAVLink, two processes on the wall clock) finished in 3.235 s;
   through PX4 SITL (SIH as the Iris, `--align`) it climbed slower from 0.3
   s, crossed no gate and touched the floor after 2.62 s. Why: the rate loop
   under the policy. A body-rate step of 2 rad/s for 0.2 s from a hover,
   flown by the same script through both and read from ODOMETRY (100 Hz):
   Jineta's loop: roll and pitch delay 15 ms, rise (10-90 %) 83 ms,
   overshoot 4 %; PX4's (its default gains, its allocation): delay 41-49
   ms, rise 135-136 ms, no overshoot; yaw reaches 90 % in neither within
   0.2 s (delay 31 ms against 97 ms). PX4's delay includes its estimate of
   the rates (filtered gyro), which the stand-in reports exact. A policy
   trained on a loop 1.6 times faster, with ~30 ms less delay, asks for
   rates on a schedule PX4 does not keep. Tests: the metrics on a first
   order with a dead time and an underdamped second order (closed forms),
   a response that never reaches 90 %, only what follows the step counting,
   interpolation between samples; Jineta's rate loop through the stand-in
   step by step (roll as pitch, rise between 50 and 110 ms, yaw slower).
   Checked by breaking the code (7 mistakes): 5 made a test fail; the
   samples before the step counted and no interpolation survived and each
   got its own test.
8. ✅ **Close the phase**: this document and the README;
   `riendas/FIRST_FLIGHTS.md`, a protocol for the first flights of a policy
   on a real drone (its profile measured, PX4 as on the drone in SITL too, a
   policy trained for it, the room's frame; on the day: a net, a radio with
   a switch to take control back and a kill switch, a hover by hand, small
   rate steps, a slower course first, every flight recorded); the loose ends
   of the real drone (51-58).

**Phase 14b — done.** PX4's rate loop in training (loose end 55), narrower
ranges (loose end 46) and the stand-in as the training's world: PX4's rate
loop modelled stage by stage from its source and checked against PX4's own
flight log in SITL; the batch engine and the environment fly it; the
stand-in plays the training's world over the network; a sensitivity tool
says which drawn numbers a policy fails; narrowed ranges with the rules of
the flights that hold them; a policy trained over PX4's loop, flown through
PX4 SITL. Changed on the way, with the author told: loose end 45's agent
never reached Claude's workspace, so the diagnosis was made with phase 11's
policy and the classical baseline, and then with the new policy (its
sensitivity is the author's to run); the planned SITL run with PX4's gains
raised to Jineta's (to confirm the cause) gave way to PX4's own flight log,
which checks the model itself; the training check needed a warm-up stage
(step 6). Tests: 1134 in Claude's workspace (Gymnasium, pymavlink and
Node.js installed there), ruff clean.

Plan agreed with the author at the start of the phase (each step: tests
green, ruff clean, commit + push; the whole phase done and checked by Claude
and applied with one block). Decided with the author: a phase 14b with all
the loose ends of the rate loop and the ranges before phase 15; the best
project rather than the cheapest ("14b completa").

1. ✅ **PX4's rate loop** (`jineta/jinete/px4.py`: `PX4RateParams`,
   `PX4RateController`, `PX4RatePilot`, `Allocation`, `allocate`,
   `butterworth`, `alpha`, `dgyro_alpha`, `saturation_flags`; the
   allocation and thrust of `riendas/thrust.py` moved in, since the
   environment needs them and nothing in `jineta` imports `riendas`;
   `riendas/px4log.py`, `tests/data/px4_sitl_rate_loop.npz`). Read in PX4's
   source (main at b5f21ea): the gyro's second-order Butterworth filter
   (IMU_GYRO_CUTOFF 40 Hz) and the D term's derivative of the filtered rate
   through a first-order filter (IMU_DGYRO_CUTOFF 20 Hz); the PID in
   normalised torque (P 0.15, I 0.2, D 0.003 for roll and pitch; P 0.2, I
   0.1 for yaw; times K), its integral updated after the torque, not while
   landed, cut in a direction the allocation saturated, smaller for large
   errors, clamped at 0.3; the yaw torque through a 2 Hz first-order filter
   (MC_YAW_TQ_CUTOFF: PX4's yaw is slow); the sequential desaturation
   without airmode (thrust only lowered, then roll, pitch, yaw with 15 % of
   headroom, thrust again) and the saturation flags for the next cycle; the
   motor model (a rotor of Jineta turns at signal x its maximum: THR_MDL_FAC
   1). PX4 SITL was built again in Claude's workspace and flown (the steps of
   phase 14 and phase 11's lap) with its logger at full rate (`SITL.md`);
   from its log every stage is replayed: the filters give PX4's rate within
   its gyro bias estimate (2e-4 rad/s) and its acceleration within 4e-5
   rad/s^2, the PID PX4's torque within 6e-8 and its integral within 4e-9,
   the allocation PX4's motors within 3e-7 (float32), over 1056 cycles of a
   step and a lap that drove the motors to their limits. Measured from
   inside PX4 (its gyro against the setpoint's moment), a 2 rad/s roll step
   in SITL: delay 21 ms, rise 134 ms, no overshoot (the 41-49 ms of phase 14
   were measured through ODOMETRY and the link); the model on Jineta's Iris
   with its motor lag: 19 ms and 129 ms (SIH's one thrust lag is not the
   Iris's rotor lag); yaw 73 ms against SITL's 75 ms to 10 %. At the
   environment's 100 Hz instead of SITL's 250 Hz the response moves by less
   than a millisecond, so the environment keeps its step; Jineta's own loop:
   delay 15 ms, rise 64-67 ms, 8-10 % overshoot. Tests: the filters against
   closed forms (DC gain, -3 dB at the cutoff, nothing at Nyquist, no peak;
   off outside 0 to half the sample rate; a first-order step; a ramp
   differentiated); the PID by hand (P times K, the integral's growth,
   factor and clamp, landed, saturation, the D term, the yaw filter); PX4's
   own unit tests of the desaturation (27 cases and the named ones); the
   flags of a saturating cycle; PX4's log stage by stage; the closed loop on
   the Iris against SITL's step (delay within 5 ms, rise within 10 %), at
   100 Hz as at 250 Hz, Jineta's loop about twice as fast, K speeds it up,
   yaw slow; the pilot's rotor speeds give the weight back; take-off; gyro
   noise. Checked by breaking the code (22 mistakes): 20 made a test fail;
   the weak rotors' threshold (never reached by a quadrotor X) and the
   saturation flags never updated survived and each got its own test.
2. ✅ **PX4's rate loop for many drones** (`jineta/escuadron/px4.py`:
   `BatchPX4RateController`, `BatchPX4RatePilot`, `allocate`): the same
   cycle with one row per drone and a factor on K per drone (`k_factor`:
   drone i flies as the reference with `px4.scaled(k_factor[i])`). Tests:
   the allocation of 500 random controls (many saturating) exactly the
   reference's; 200 cycles of random setpoints with landed drones and their
   own K within 1e-12; 3 s of closed flight within 1e-9; resets; each
   drone's own maximum speed; gyro noise per drone. Checked by breaking the
   code (12 mistakes): 11 made a test fail; the weak rotors' threshold
   survived and got its own test.
3. ✅ **Training over PX4's loop** (`Realism.autopilot`; `PX4_LAB`,
   `RANDOMISED_PX4_LAB`; `Randomization.rate_loop`, x [0.8, 1.25] log, and
   `draw_rate_loop`, drawn only over PX4's loop so that the draws over
   Jineta's are phase 12's; the realism's label). PX4's gyro reads the
   sensors' noise (density / sqrt(dt)) from the environment's generator.
   Over PX4's loop phase 11's policy crashes into the first gate (~1 s,
   no gate), as through PX4 in SITL it crossed none, and of the randomised
   lab's drones (phase 12 ranges) it flies 0.4 % (10.2 % over Jineta's). An environment step
   costs ~10 % more (11.2 ms against 10.1 ms for 256 drones). Tests: an
   episode is the reference engine's through `PX4RatePilot` (1e-9); Jineta's
   loop the default; phase 11's policy over each loop; the gyro's noise and
   generator; each drawn drone's K in its range, uniform in the logarithm;
   no K drawn over Jineta's loop; the labels. Checked by breaking the code (7
   mistakes): 6 made a test fail; the K drawn uniformly instead of in its
   logarithm survived and got its own test.
4. ✅ **The stand-in plays the training's world** (`StandIn(..., px4,
   sensors, latency, seed)`; `python -m riendas.standin --px4-loop --sensors
   --latency S --lab`): PX4's rate loop instead of Jineta's, the onboard
   estimate as ODOMETRY with its gyro's noise in PX4's loop, and each
   setpoint held `latency` before the rate loop gets it (on top of the
   network's own). Tests: phase 11's lap through PX4's loop over the network
   is the environment's (crash moment and place within 1e-3); 19 ms more
   than the network's 1 ms is the environment's 20 ms latency; the reported
   state is the estimate; the command line names the lab it plays. Checked
   by breaking the code (7 mistakes): each made a test fail.
5. ✅ **Which drones a policy fails, and narrowed ranges**
   (`examples/sensitivity.py`: `drawn_drones`, `success_by_thirds`;
   `randomization.NARROWED`, in `RANDOMISED_PX4_LAB`; `train_realism
   --px4-loop`; `realism_policy` with PX4's loop; the rules in
   `FIRST_FLIGHTS.md`). The mean action flies 1024 drawn drones never seen
   in training; for every drawn number the drones are split in thirds and
   each third's share that finishes printed. Phase 11's policy (Jineta's
   loop, phase 12 ranges, 9.6 % overall): thrust-to-weight 0 % / 1.2 % /
   27.5 % (thirds from 1.17, 1.52, 1.70 to 2.23); battery (maximum rotor
   speed) 0.6 / 9.4 / 18.7 %; latency 16.4 / 9.7 / 2.6 %; least rotor drag
   1.5 %. The classical baseline (60 %): the most rotor drag 5.3 %, the rest
   flat. Narrowed, each to a rule a real drone can be held to: mass and
   thrust within 5 % (weighed; a thrust stand), battery above 0.9 of its
   full voltage (~3.8 V a cell), latency 5-30 ms (the stand-in on the
   author's computer: median 4.5 ms, max 26.7 ms); the thrust-to-weight
   ratio from 1.39 to 2.10 (it was 1.12 to 2.32). With them, over Jineta's
   loop, phase 11's policy flies 15.2 % and the baseline 63.9 %. The phase
   12 ranges stay `Randomization()`'s and `RANDOMISED_LAB`'s. Tests: the
   drones read are the environment's (both loops); the thirds; a realism
   without draws refused; the narrowed ranges and their thrust-to-weight by
   hand; the labels tell the ranges apart. Checked by breaking the code (4
   mistakes): each made a test fail.
6. ✅ **A policy over PX4's loop** (`policies/px4_course.npz`;
   `train_realism --warmup`). In Claude's workspace (2 workers, 512 drones):
   phase 11's policy continued straight in the narrowed randomised lab over
   PX4's loop did not learn again (8.2 M steps, 0 of 64 drawn drones at
   every evaluation); warmed up over PX4's loop alone first (no lab, the
   profile's drone; 14 M steps, ~14 min) it flew the course again (3.237 s,
   10.9 cm, and crashes over Jineta's loop: the mirror of phase 11's
   policy); then 10 M steps in the randomised lab (12 min) took it from 11
   to 20-22 of the training's 64 drones by 4 M and no further. Kept: the
   last agent, which flies 31.0 % of 1024 drones never flown (the
   training's best, chosen on 64 drones, 26.5 %; phase 11's, 0.8 % of 256);
   15.2 % of 1024 drawn from the phase 12 ranges over PX4's loop (the
   narrowed ranges double its share); 3.395 s over PX4's loop alone (closest
   4.3 cm), 3.564
   s in the PX4 lab. Its sensitivity (1024 drones): latency and the loop's
   K flat (31/34/28 %, 31/34/29 %); still failing: least rotor drag 7.9 %
   (most, 55 %) and the lowest thrust-to-weight 13.8 % (highest 49.4 %).
   **Through PX4 SITL** (SIH as the Iris, `--align`, PX4 booted afresh, 3
   flights): it crossed three gates at 1.06, 1.63-1.65 and 2.57-2.60 s
   (Jineta over PX4's loop: 1.05, 1.61, 2.63 s; with the motor lag 1.08,
   1.65, 2.71 s) and touched the last one at 3.33 s, every time; phase 11's
   crossed none. Recipe for the author's computer: `python -m
   examples.train_realism --px4-loop --start policies/first_course.npz
   --no-stop --warmup 10e6 --refine 20e6 --workers 8 --drones 1024 --out
   runs/px4_course`. Tests: it flies the course over PX4's loop (3.395 +-
   0.05 s) and in the PX4 lab, not over Jineta's; it flies more than 15 % of
   64 drawn drones (36 % here).
7. ✅ **Close the phase**: this document and the README.

**Phase 15 — done.** The builder: environments and drones written by any
user, as files, validated with clear errors, and carried by every agent
trained on them. A drone file holds a profile, the parameters of its PX4's
rate loop by PX4's names (or its own QGroundControl file, checked against
its rotors) and its ranges, every section with its source; the Holybro X500
is the first drone written only as a file. Course files check their gates'
frames and ways; a drone is checked for fitting a course, and the
environment refuses one that does not. Every agent keeps its world (course,
drone, realism), and the examples, `riendas` and the stand-in fly it in it.
`python -m taller` checks and starts files; `python -m tribuna <course>`
shows a course and a drone before anything flies them. Loose end 64 fixed:
the stand-in's latency is the total. Changed on the way, with the author
told at the end: PX4's allocation is compared as its normalised mix, not
rotor by rotor in metres (the real X500 V2's airframe gives its rotors as
a +-1 square); drone files may measure positions from another point than
the centre of mass (`center_of_mass`, for the X500's model); `sweep` takes
a profile (the baseline on another drone); the viewer hides the training's
charts for a preview, and its step labels are rounded (0.6, not
0.6000000000000001). Tests: 1268 in Claude's workspace (Gymnasium,
pymavlink and Node.js installed there), ruff clean.

Plan agreed with the author at the start of the phase (December 2026; each
step: tests green, ruff clean, one commit; the whole phase done and checked by
Claude and applied with one block). Found when the phase was planned: the
Iris was fixed in the training (`train` took no profile; recordings drew
the Iris's shape whatever flew) and in `riendas`; an agent kept its course by
name only and its realism as a label that `realism_from_label` guessed back
(custom ranges and PX4 parameters could not be rebuilt); course files did
not check gates against obstacles or each other, nor whether a drone fits.
Decided with the author: every section of a drone file has a required
`source`; the Iris stays in code and `drones/iris.yaml` is its template,
tied to it by a test; the second drone is the Holybro X500 (PX4's reference
quadrotor, open data; not agile: loose end 9 stays open); the whole phase,
the viewer's preview included; no graphical editor in this phase.

1. ✅ **The stand-in's latency is the total** (loose end 64;
   `StandIn.late`): a setpoint reaches the rate loop at the time of the
   sample it answers plus the latency, so the network's share is taken off
   command by command; one later than that is flown at once and counted
   (`summary` says how many); `--latency` is the total, `--lab` 20 ms in
   all. A setpoint whose stamp is another program's clock (the neutral ones
   before a lap) is held the latency after its arrival, and neither measured
   nor counted. Tests: 20 ms in all over a network of 1 ms, 1-6 ms and
   9-17 ms is the environment's 20 ms lap; 5 ms over 6 ms of network: every
   command late, flown at the next step (the environment's 10 ms); each
   setpoint due by its own sample, in the order of their due times. Checked
   by breaking the code (9 mistakes): 7 made a test fail; the due times not
   kept in order and a stamp of another clock taken as this one survived
   and got their own test.
2. ✅ **Drone files** (`jineta/picadero/drone.py`: `Drone`, `load_drone`,
   `drone_from_dict`, `drone_to_dict`, `IRIS_DRONE`, `px4_file`;
   `jineta/core/strict.py`, shared with `campo/course.py`;
   `PX4RateParams.to_px4`, `from_px4`, `PX4_NAMES`, `px4_parameter_names`
   in `jinete/px4.py`; `drones/iris.yaml`). Tests: the file is the code's
   Iris number for number (every field, the gear's springs, the 13 spheres,
   the gains); written back through JSON and YAML, the same drone (every
   number of the vehicle, a full inertia tensor, its own PX4 and ranges);
   flu and frd agree; left out, the defaults and their sources; PX4's names
   (one given, the rest PX4's); presets of ranges with changes; the gear's
   springs by hand (4 k sink = m g; the damping ratio); the hitbox holds its
   box and its rotors' rims; 31 mistakes in a file, each naming its place;
   the file's name and bad YAML. Checked by breaking the code (18
   mistakes): 16 made a test fail; the motors' lag down not written back
   (the round trip compared only the written form) and `from_px4` taking an
   unknown name survived and got their own test.
3. ✅ **A real drone's PX4** (`jineta/picadero/px4_parameters.py`:
   `read_parameters`, `rate_loop`, `px4_mix`, `check_geometry`, `notes`,
   `NOT_MODELLED`; a drone file's `px4.file`; `riendas.sih.drone_parameters`,
   `python -m riendas.sih --drone`, which now sets PX4's rate loop too: 61
   parameters). QGroundControl's format read in its source
   (`ParameterManager::writeParametersToStream`), PX4's defaults of
   `CA_ROTORn_CT` (6.5) and `_KM` (0.05) in its `control_allocator` module.
   Changed on the way: PX4's allocation compared as its normalised mix
   (`MIX_TOLERANCE` 0.05), not rotor by rotor within 1 cm, since PX4's own
   airframe of the real X500 V2 gives its rotors as a +-1 square, which is
   a square in metres for PX4. Tests: both formats (float32 values, the
   last value of a name kept, shell lines left out); broken files; the rate
   loop taken and the defaults kept, THR_MDL_FAC not taken; each feature not
   modelled refused (6); the Iris's allocation is its frame, at any scale,
   height, default moment constant and thrust, a centimetre out; another
   frame refused (6 ways: count, a rotor 2.5 cm out in y or x, a spin, a
   tilted rotor, a position missing); a +-1 square is not the Iris; the
   notes; a drone file reads its PX4 file, its own names win, another frame
   refused, a missing file; SIH's and PX4's 61 parameters from a drone, set
   and confirmed by the stand-in. Checked by breaking the code (16 + 9
   mistakes, before and after the change): each made a test fail.
4. ✅ **The Holybro X500, only as a file** (`drones/x500.yaml`; drone files'
   `center_of_mass`). PX4-gazebo-models at e5997f4 (`x500_base`, `x500`)
   for the vehicle, gear and hitbox; PX4's airframe `4019_x500_v2` (the real
   drone's, at 1453571) for its rate loop (P 0.14, I 0.3, D 0.004 for roll
   and pitch, gyro cutoff 30 Hz); `4001_gz_x500` (the Gazebo model's)
   leaves PX4's defaults. Mass 2.064 kg (the body's 2.0 and four rotors'
   links), inertia of the whole about its centre of mass (10 % above the
   body's: the rotors' parallel-axis terms, which the Iris's profile leaves
   out at 1-3 %), thrust-to-weight 1.69, hover thrust 0.592 (PX4's gz
   airframe: MPC_THR_HOVER 0.6), 23 spheres. Tests: mass and inertia by
   hand from the model; the rotors from the centre of mass and the motor
   model; every collision box of the model (and each blade swept round)
   inside the hitbox; the skids on the floor; both PX4 airframes allocate
   its frame (the moment constant noted: PX4's 0.05, the model's 0.016); its
   rate loop the real X500 V2's; it takes off and hovers with Jineta's loops
   and the Iris's gains. Checked by breaking the code and the file (4 + 7
   mistakes): 10 made a test fail; the legs given as upright boxes instead
   of their bounding boxes survived: the plate's and the skids' spheres
   already hold the tilted legs, which is what the test asks.
5. ✅ **Course checks** (`campo.course`: `check_ways`, `CLEAR_WAY`,
   `SPACING`, `Fit`, `drone_fit`, `check_fit`; `course_from_dict(data,
   ways=True)`; `CourseEnv` refuses a drone that does not fit with its
   margin). Tests: the frame's samples on its centre line (the signed
   distance -t/2), close together, their reach; the way's samples fill the
   opening 0.5 m in front and behind; the first course and random ones pass;
   a crate on a bar, two frames touching, a box in front (0.45 m refused, 0.56
   m taken), a pole 2 cm across between the samples, a wall, a gate in
   another's way; the generator's last call; the Iris on the first course
   by hand (1.22 m from the wall behind it; 0.45 m through a 1.6 m rectangle
   and a 0.8 m ring); a gate too small, a box beside the start, its heading,
   a ring standing beside it; the environment with and without its 5 cm.
   1300 random courses (300 seeds x 3, and the validation and test seeds)
   are those of before, byte for byte. Checked by breaking the code (15
   mistakes): 12 made a test fail; the way's 5 cm, the frames near the
   start and the start's heading survived and got their own tests.
6. ✅ **The world travels with the agent** (`jineta/picadero/world.py`:
   `World`, `world_info`, `world_of`, `world_to_dict`, `world_from_dict`,
   `realism_to_dict`, `realism_from_dict`, `realism_for`, `WORLD_KEY`;
   `realism_label` and `realism_from_label` moved there; `train(...,
   drone)`, `train_random(..., drone)`; `sweep(..., profile)`;
   `--course`/`--drone` in `train_course`, `train_random`, `train_realism`,
   `record_agent`, `sensitivity`, `policy_course` (`--ideal`),
   `riendas.standin --agent`, `riendas.__main__.agent_world`,
   `riendas.standin.stand_in_for`). Tests: realisms (the presets and one of
   their own) and worlds through JSON; kept in an agent's file; the agents
   of phases 11-14b by their label (with a stop); a realism for a drone; a
   short training of the X500 keeps its course, drone and realism, its
   recordings draw it and keep no world, its laps are the X500's (not the
   Iris's), flown again in its world as in training; a random-course
   training keeps its drone and validates with it; `record_agent`,
   `sensitivity` (the X500's drawn thrust-to-weight) and `riendas` fly its
   world; through the stand-in playing its world over UDP its path is the
   environment's within 2.4e-7 m; the stand-in refuses effects with an
   agent. Checked by breaking the code (22 mistakes): 18 made a test fail;
   an old label's stop, the training on the Iris, the random courses'
   validation on the Iris and `sensitivity`'s numbers of the Iris survived
   and got their own tests.
7. ✅ **`python -m taller`** (`taller/check.py`: `check`, `read`, `kind_of`,
   `describe_drone`, `describe_course`, `describe_fit`, `thrust_to_weight`,
   `drawn_thrust_to_weight`, `template`; `taller/__main__.py`). Tests: the
   Iris and the first course by hand (1.90, 0.527, 1.39-2.10 drawn, 0.45 m
   through the gates); the X500's own PX4 and gains; a course alone with
   the Iris; a mistake, a drone that does not fit, a gap under the margin;
   a PX4 file's notes; files of neither kind, missing, two drones; each
   template checks and is not written twice. Checked by breaking the code
   (11 mistakes): each made a test fail.
8. ✅ **The viewer's preview** (`tribuna/preview.py`: `preview`; a lap
   `standing`, `recording.STATUSES`; `Feed` and `start` take a recording;
   `python -m tribuna <course.yaml> [--drone]`; the page: `describe` of a
   preview, the charts hidden, `standing`'s colour). Tests: the drone
   standing on the start (its rest height, heading, shape); only `standing`
   added; served as any recording; the command line with and without a
   drone, a file that cannot be read, `--drone` without a course; the page's
   playback of a preview (node). Looked at in headless Chrome: the course,
   the X500 on its start and its hitbox. Checked by breaking the code (8
   mistakes): each made a test fail (two made the viewer start for real
   until the test was told to stop it there).
9. ✅ **Close the phase**: a training of the X500 in Claude's workspace (2
   workers, 512 drones, `train_realism --drone drones/x500.yaml --px4-loop
   --start policies/px4_course.npz --warmup`). The Iris's PX4 policy,
   unchanged, crashes after two gates over the X500's loop and finishes none
   of its drawn drones. 6 M steps over the X500's PX4 loop alone finished no
   lap (the return rose from 1.6 to 12.5), and a randomised-lab stage from
   there finished none of 64 drones; 14 M more over its loop alone finished
   laps from 2.3 M steps on, the best kept (the fastest keeping 5 cm) 6.716 s
   at 2.6 M (7.9 cm), the lap then stuck at 6.8-6.9 s and worse after 11 M;
   3 M in the randomised lab from that agent:
   0.4 % of 256 drones never flown (the warm-up's best: 1.6 %, 6.95 s on
   average). The whole chain checked with it: its drone file, its world kept
   in its agent and read back, flown again in it, and through the stand-in
   playing its world over UDP the same lap (6.715894 s, within 5e-8 s). Its
   real training is the author's (loose end 69). This document and the README.

**Phase 15b — done.** The X500 learns its randomised lab by starting from a
copy of the classical path follower, not from the Iris's policy. Inserted
before phase 16 with the author (December 2026), after his X500 trainings
failed. The idea and its first code came from another assistant the author
consulted; Claude checked it (the same code on phase 15's commit, its run
reproduced, its agents measured with Claude's own scripts) and wrote it as a
step of this project. Tests: 1279 in Claude's workspace, ruff clean.

What was measured before it (256 drawn X500s, seed 12345, over PX4's loop,
no stop, unless said):
- The author's trainings from the Iris's PX4 policy: `runs/x500_course`
  (20 M steps over the X500's loop alone, then 20 M in its lab): the warm-up
  never finished a lap, the lab 0 of 64; `runs/x500_course_b` (20 M in the
  lab from the warm-up's best of Claude's workspace, phase 15 step 9): 0.4 %;
  `runs/x500_course_c` (40 M more from b's last; measured at 22 M): none,
  the return still rising slowly (2 to 5).
- Why: every policy (the Iris's, the author's, Claude's) leans 33-48
  degrees within 0.4-0.6 s of the take-off to reach the first gate (5
  drones measured each, from the weakest to the strongest). Leaning by
  an angle, the thrust holds the drone up only by its cosine: not to sink,
  the usable thrust-to-weight (the drawn one times 0.9, the action's top)
  must be at least 1 / cos 45 = 1.41. The drawn X500s' is 1.13-1.63
  (median 1.37; the Iris's 1.27-1.83: the X500's model has a
  thrust-to-weight of 1.69, and the battery above 0.9 leaves 81 % of the
  thrust). The weaker half skims the floor and hits it within 0.7-1.2 s;
  of the policies only `x500_course_c` gets 27-28 % of them through the
  first gate, the others 0-3 %. The latency changes little. A policy sees
  no thrust-to-weight and has no memory, so it must fly every drone the
  same way.
- The path follower at `train_realism`'s settings (5 m/s) takes every drawn
  X500 through the first gate (it climbs first) and finishes 18 % (0-5 %
  of the weaker half).
- Tried in Claude's workspace, without success: the Iris's policy with its
  thrust scaled by the mass ratio (no change); 6 M steps on the nominal
  X500 without draws (100 % of the nominal drone, none of the weaker half
  through the first gate); then half the ranges (6 M) and the whole ranges
  (8 M): 2.3 %.

1. ✅ **Imitation of the path follower** (`jineta/picadero/imitation.py`:
   `TEACHER`, `fit_actions`, `imitate_baseline`; `PPOSettings.freeze_normalizer`;
   `run_training(..., judge_initial)` and `train(..., judge_initial)`;
   `train_realism --imitate-baseline`, the teacher measured beside the
   agent, `measure_baseline`). The teacher, the path follower slowed down
   (3 m/s, 5 m/s^2 in corners, 4 m/s^2 braking), flies 96 drones of the
   target lab for 550 commands with noise of 0.06 added to what is sent;
   a new agent's normaliser is fitted on the 52 800 observations and its
   network on the clean commands (least squares, Adam, 25 epochs); PPO
   refines it with the normaliser fixed and the imitated agent itself
   competing for `best.npz`. Every training now also judges its last
   update. Measured (Claude's workspace, the author's other assistant's
   numbers reproduced): the teacher 254/256 (seed 12345) and 256/256
   (45678), 8.62 and 8.61 s; the copy 256/256 on both, 8.65 and 8.63 s,
   3.5 cm at the closest, 100 % in every third of every drawn number (64
   drones); it climbs level first (0-1 degrees in the first 0.4 s, the
   teacher's 0.5 m straight up) and leans at most 29 degrees in the first
   second;
   PPO's 0.25 M steps after it kept 256/256 but slower (8.96 s); one
   minute in all. Changed from the other assistant's version: the
   teacher's settings named and measured, the fit a function of its own
   tested on a known function, the teacher measured beside the agent, the
   run's folder `runs/x500_imitation` (theirs was the author's failed
   run's name), node's test reporter fixed to TAP (its summary lines;
   reported on Node 24, not checked here: Node 22 passes either way).
   Tests: the fit learns a known function of inputs of scales 0.1 to 10 on
   inputs it never saw (90 % of the variance); its refusals; the teacher
   flies 32 drawn X500s of 32, the faster settings 7; the copy flies 16 of
   16 it never saw in 8.4-8.9 s; the teacher's refusals (no lap, a stop,
   no noise); the starting agent wins `best.npz` and the last update is
   judged; the normaliser learns the rollouts unless fixed; the command
   line's refusals and its wiring. Checked by breaking the code (17
   mistakes): 16 made a test fail; the fit's step falling to zero, made
   constant, survived: equivalent in effect (256/256 on both seeds, 0.05 s
   slower; it fits the known function better), kept as measured.
2. ✅ **Close the phase**: this document and the README.

After phase 15b (December 2026), measured, not yet part of the project:
- The author's `runs/x500_imitation` (the recipe above): PPO made the copy
  slower at every evaluation (64 drones: 8.63 s, then 8.74, 8.81, 8.94 s
  over 0.25 M steps), so `best.npz` is the copy itself.
- A faster teacher from the author's other assistant (`--race`,
  `picadero/trajectory.py`): a cubic spline from the start through the
  gates' centres (a smooth curve whose pieces are cubic polynomials joined
  with no jump in velocity or acceleration), timed by hand for this course
  (1.65, 2.70, 4.45, 5.75 s at the gates), followed with feed-forward of
  its acceleration and about fifteen gains tuned by hand; PPO with longer
  rollouts (320 steps), a time weight of 1.5 and a crash penalty of 12.
  Checked in Claude's workspace (on phase 15b's commit, full test run 1291
  passed; 256 drawn X500s, seeds 12345 and 45678): the teacher alone
  256/256 on both, 5.89 s; its copy 5.91 and 5.88 s; after PPO (0.74 M
  steps) 5.79 and 5.76 s, 100 % in every half of thrust-to-weight and of
  latency; it leans at most 24-25 degrees at the take-off; the run
  reproduced in 1.9 min (5.83 s, 11.8 cm at the closest; PPO not
  identical bit for bit between computers). Its "5.30 s, 99.2 %" was not
  checked (no files). Not taken as it is: its times and gains fit one
  drone on one course, the spline does not look at the obstacles, the
  teacher is tested only through its copy, and it uses a private function
  (`escuadron.control._attitudes_from`). Phase 16 starts from it.

**Phase 16 — done: the automatic teacher.** Agreed with the author
(December 2026) to come before the final README and demo: a program meant
to train any drone on any course cannot need a person to tune a teacher
for each pair. Given a drone file and a course file, and nothing tuned by
hand: a path through the gates clear of everything, timed from the drone's
limits, followed by a controller with the drone's own gains, a policy that
imitates it, PPO that makes it faster, and the stop after the finish.
Planned with the author at the start of the phase; on each open choice he
asked for Claude's recommendation, aiming at the best final product (the
decisions are in section 6). Starting point: the other assistant's timed
spline (phase 15b's entry, after its steps); from it are kept the general
`imitate(env, act, ...)` and its PPO settings, not its hand-set times and
gains, `--race` or `--gate-times`. Tests: 1328 in Claude's workspace, ruff
clean (1279 at its start).

Measured before the plan, in Claude's workspace (rough, to set
expectations): the weakest drone the ranges allow (all their worst ends at
once: thrust coefficient x 0.95, rotor speed x 0.9, mass x 1.05, the thrust
range's top 0.9) has a usable thrust-to-weight of 1.114 for the X500 (4.8
m/s^2 sideways, 26 degrees, 1.1 m/s^2 to climb) and 1.251 for the Iris
(7.4 m/s^2, 37 degrees); the 1.13 and 1.27 written after phase 15b were
the weakest of 256 drawn drones. With that budget, ideal tracking and no
drag, the X500's fastest lap of the first course along a spline through
the gates' centres is about 6.2 s (8.1 s if every gate is crossed
straight from 1 m before it to 1 m after; 5.0 s with the median drawn
drone's budget): the hand-timed 5.8 s asked more than the weakest drone
can do, and PPO is to win the difference back.

Plan of steps (each: tests green, ruff clean, commit + push):
1. ✅ **The path** (`jineta/picadero/plan.py`: `SmoothPath`, `plan_path`,
   `CoursePath`, `stop_run`, `PlanError`; `Hitbox.reach`). A C2 cubic
   spline by chord length from the drone standing on its start (leaving
   straight up) through every gate's centre to the end of a stop run
   straight on along the last gate's heading, as far as the room allows;
   tabulated every 1 cm of arc length (point, unit tangent, curvature
   vector d2p/ds2). Checked every 5 cm (`SPACING`) with the drone as a
   sphere of its reach (the largest |c| + r of its hitbox: 0.385 m the
   Iris, 0.392 m the X500) against the walls, the ceiling, the floor (once
   climbed clear of it), the obstacles and every frame: a gap of the
   training's margin (5 cm) plus half a spacing at the samples, so the
   margin holds everywhere. Repaired one worst gap at a time: a gate
   crossed too slanted gets an entry and an exit point along its heading
   (a quarter, half, all of `CLEAR_WAY`; the last gate none: its stop run
   is its exit), anything else a waypoint moved away along the gradient
   of its signed distance; refused by name after 30 repairs (also a gate
   whose centre leaves no margin to the sphere, no room to go on past the
   last gate, something within the margin of the take-off). Measured: 200
   random courses (seed 1) planned for both drones, 36 with an entry and
   exit at some gate, 1 with a moved waypoint; the first course with an
   entry and exit of 0.125 m at its third gate (turned 30 degrees from the
   way to it), nothing else. Tests: a straight path's length and no
   curvature; half a circle's length (pi R) and curvature (1/R, inwards);
   the curvature as the tangent's turn per metre on uneven waypoints;
   refusals of what is not a curve; the first course with both drones
   (from the start straight up, through every centre in order along the
   gates' headings, the stop run, clear on the whole 1 cm table); the stop
   run against a wall by hand; a gate turned 60 degrees crossed within 5
   degrees of its heading (one turned 40 as it is); a column beside the
   way passed with the margin; two columns on either side passed in
   order; the gaps sampled every spacing (a rod on a sample); the
   refusals by name; 12 random courses with each drone; the reach by
   hand. Checked by breaking the code (24 mistakes): 23 made a test fail;
   an exit point given to the last gate survived: equivalent in practice
   (the last gate never needed an entry, in the 400 plans and a scan of
   slanted last gates: the path already leaves it along its heading).
   Tests: 1295 in Claude's workspace, ruff clean. (The straightening was
   tried gentler in step 2, turning the crossing only part of the way: 0.3
   s faster on paper on 36 random courses, but flown by the teacher it
   failed more drones, 118-123 of 128 on the first course against
   126-127: the crossing along the gate's heading was kept.)
2. ✅ **The schedule** (`jineta/picadero/schedule.py`: `Budget` (`of`,
   `drawn`, `drag`, `thrust_to_weight`), `interval`, `Schedule` (`time_at`,
   `speed_at`, `gate_times`, `finish_time`, `end_time`)). The budget of the
   weakest drone of the ranges: the thrust per unit mass at the top of the
   thrust range for the weakest rotors and the heaviest mass, the least
   upward thrust for the strongest at the bottom, the velocity loop's
   largest tilt, the drag from its least to its most (rotor drag times the
   rotor speed, linear in v; body drag, quadratic), and a jerk: tilting at
   the attitude loop's largest rate w changes the sideways acceleration by
   about g w (X500 and Iris: 34 m/s^3). The possible thrust is a ball, a
   half-space and a cone: on the line of f as the speeding up changes, one
   interval (checked against a brute-force search). Speed limits: the
   turn's (bisection), the jerk's (v^3 |dk/ds| at most the jerk); then the
   backward pass (the fastest speed from which braking as hard as possible
   still reaches the next point within its own) and the forward pass:
   every step's speeding up within the budget for every drag (a first
   version clipped the forward pass to the speed limit and asked up to 1.4
   m/s^2 more than the budget where the limit's slope was not a possible
   acceleration). An optional rest point (the teacher's stop). Measured:
   X500 1.114, Iris 1.251 (usable thrust-to-weight of the weakest drone);
   the first course's schedule 6.55 s (X500) and 5.73 s (Iris), with the
   jerk limit (6.33 and 5.49 without; the jerk limit saved r5 of the design
   courses, 26 to 55 of 64 drawn Iris, and three courses of four with the
   nominal Iris without realism). The attitude-turned hitbox check planned
   here was not done: the sphere is robust to a drone tilted otherwise
   than planned, and the crashes measured were not where it is cautious
   (loose end 73). Tests (12): the X500's budget by hand; the refusals;
   the intervals against 80 001 values, 300 cases; a straight line from
   rest to rest (thrust-bound, tilt-bound: t = 2 sqrt(L / a)); a climb; the
   turn's limit on a circle; the drag's terminal speed against an
   integration of its own; the first course within the budget at every
   step; the rest point; the jerk's limit.
3. ✅ **The teacher** (`jineta/picadero/teacher.py`: `AutoTeacher`,
   `thrust_per_mass`, `headings`; `jinete.control.PositionGains`,
   `PX4_POSITION_GAINS` and `MultirotorGains.position`; drone files'
   optional `gains.position`; `escuadron.control.BatchVelocityController`'s
   `feedforward` and `anti_windup`). It follows the path, not a clock: its
   progress the closest point a metre ahead, never back; the velocity
   command the schedule's speed along the tangent plus PX4's position loop
   (0.95, 1.0); the velocity loop the drone file's, with PX4's anti-windup
   (the vertical integral held while the thrust is at its limit that way,
   the horizontal one less 2 / kp times what the tilt limit took off); the
   schedule's acceleration and the drag fed forward, read a lag of the
   attitude loop ahead in the schedule's time (1 / kp: 0.2 s); the thrust
   asked for the drawn drones on average (E[mass] / E[thrust]); the nose
   along the path. Found by flying it, each measured on drawn drones:
   - the start: following the path from rest gives no speed to follow; a
     drawn X500 with 79 % of the profile's thrust sat on the floor for 30
     s; until the schedule's first lag time the speed asked for is the
     schedule's then;
   - the lead: read ahead in distance or with the speed ahead too, the
     drones flew faster than the schedule and crashed; the acceleration
     alone, ahead in time: 0.15-0.2 s good for both drones (the Iris fails
     from 0.25 s, the X500 below 0.15 s); with the mean latency added
     (0.217 s) the Iris finished 53 of 64 against 62;
   - the drag: at the drone's own speed it pushes a fast drone faster; at
     the schedule's, along the velocity, it left the Iris 0.36 m above the
     path at 7 m/s: rotors tilted 45 degrees drag up as well as back (the
     model's rotor drag acts in their plane); with the attitude, gone;
   - the turn at the drone's own speed, or scaled by its speed against the
     schedule's, did worse (17 and 39 of 64 drawn Iris on a random course
     against 43);
   - no reserve of the budget for the feedback (80-90 % of the sideways
     acceleration): it helped the X500 a little and the Iris not at all;
   - a larger margin of the path (15 or 25 cm) mended one course and
     marred another.
   Its tests: the means by hand; the headings; the nominal Iris without
   realism on a straight course (6 % behind its schedule, within 18 cm of
   the path); a weak drone lifted by the start's rule (1 m in 3 s; without
   it 0.23 m, on the floor); the reset per drone; the X500's strongest and
   slowest corners it does not know; 32 drawn X500s on the first course;
   the stop; progress never back and PX4's anti-windup. The X500 with every
   range at its weakest thrust and most drag at once crashes (loose end
   74).
4. ✅ **Training** (`imitation.imitate` for any teacher; `teacher.teach`;
   `train_realism --teacher` in place of `--imitate-baseline`;
   `imitation.TEACHER` and `imitate_baseline` removed: the path follower
   stays the classical time to beat). Demonstrations: 96 drones of the
   target lab for a lap and a half of the schedule (to rest after the
   finish), the stop included unless `--no-stop`; PPO with the normaliser
   fixed, 320-step rollouts, time 1.5, crash 12, the policy's spread 0.035,
   an evaluation every 4 updates (the other assistant's settings, the same
   for every pair). Measured, the X500 on the first course (256 drawn
   drones it never flew, seed 12345; 737 280 steps, 2-3 min in Claude's
   workspace): without the stop the best agent 97.3 % in 6.79 s, its
   teacher 97.3 % in 6.84 s (the copy alone: 128 of 128 in 6.89 s, its
   teacher 125 in 6.83); with the stop the best agent 92.2 % in 6.74 s that
   also stop, the teacher 97.3 % in 6.84 s (the copy alone 102 of 128: it
   brakes worse than its teacher). PPO took little off the lap (6.80 to
   6.76 s at its evaluations, loose end 76). The Iris's copy: 128 of 128
   in 5.91 s without the stop (its teacher 127, 5.91 s), 108 with it.
   Tests (13): `imitate` with any teacher (phase 15b's slow path follower,
   its copy as before); the automatic teacher's copy on drones it never saw
   (with and without the stop); refusals; the command line's refusals and
   wiring.
5. ✅ **The stop after the finish** (loose end 71): done within steps 2-4
   (changed from the plan, which had it as a step of its own: the
   schedule's rest point, the teacher's, the demonstrations with the stop).
   Brought to rest at the end of its stop run, most drawn drones hit the
   wall beyond (33 of 64 X500s stopped on the first course): it comes to
   rest half way down the run, the other half kept for the drones that
   brake worse (64 of 64; the lap 0.1 s slower: the finish crossed slower).
6. ✅ **The measure** (`examples/teacher_survey.py`, its tests (5)): for
   each drone the first course and `--courses` random ones, the stop
   included; the plan or its refusal, the teacher, its copy, and PPO on
   the first `--train`; a CSV and a summary. Its random courses (seed 7 by
   default) are not the ones the teacher was designed on (seed 2026: the
   first ten of `random_course` from it). Measured in Claude's workspace
   (64 drawn drones, seed 12345, the stop included, no PPO):
   | | courses planned | teacher >= 95 % | teacher mean (min) | copy >= 95 % | copy mean (min) |
   |---|---|---|---|---|---|
   | Iris, seed 7 | 11 of 11 | 5 | 93 % (84 %) | 3 | 90 % (80 %) |
   | X500, seed 7 | 11 of 11 | 8 | 96 % (81 %) | 3 | 82 % (62 %) |
   | Iris, seed 2026 (designed on) | 11 of 11 | 7 | 94 % (69 %) | 6 | 90 % (64 %) |
   | X500, seed 2026 (designed on) | 11 of 11 | 11 | 99 % (97 %) | 4 | 88 % (41 %) |
   The teacher flies within 0.06 s of its schedule on average.
   Measured on the author's computer (December 2026, 8 workers; `--courses
   20 --train 6`, seed 7, 256 drawn drones, the stop included; about 2 h):
   all 42 planned;
   | | teacher >= 95 % | teacher mean (median, min) | copy >= 95 % | copy mean (min) |
   |---|---|---|---|---|
   | Iris, 21 courses | 8 | 89 % (93 %, 59 %) | 4 | 84 % (53 %) |
   | X500, 21 courses | 16 | 94 % (98 %, 55 %) | 6 | 81 % (48 %) |
   PPO (0.74 M steps) on the first 6 courses of each: the X500 from 78 %
   on average (the copy) to 95 % (95 % or more on 5 of 6), the Iris from 80
   % to 93 % (on 3 of 6); the lap within 0.1 s of the copy's either way.
   The hardest courses for both: random19 (Iris 59 %, X500 72 %) and
   random15 (X500 55 %, Iris 82 %). And `train_realism --teacher` with the
   X500 on the first course for 2.95 M steps (16.9 min, 4 workers): 98.8 %
   of the 256 drawn drones finish and stop, in 6.83 s, closest 13.7 cm
   (its teacher 97.3 %, 6.84 s); its mean training lap stayed 6.7-6.8 s
   from the first update to the last (loose end 76).
7. ✅ **Close the phase**: this document and the README.

**Phase 17 — done: the final README and the demo.** Agreed with the author
(December 2026; he asked for Claude's recommendation on each choice, aiming
at the best final product, and for the whole phase at once, every step
committed by one block of commands). What phase 16 makes true is to be seen
and tried: a drone file and a course file in, a policy that flies them out.

Loose end 76 (PPO makes the copy safer, not faster) was looked at first, in
Claude's workspace (the X500 on the first course, 0.74 M steps, one run of
each; phase 16's settings otherwise): a time weight of 6 instead of 1.5 gave
85.5 % of the 256 drawn drones that finish and stop, in 6.84 s (92.2 % in
6.74 s with 1.5): not faster, less safe; the teacher timed for the nominal
X500 instead of the weakest drawn one asked for 4.60 s, and finished 1 of
its 96 demonstration drones (its copy 0 of 64). A policy cannot tell which
drone it flies, so a lap every drawn drone survives is the weakest drone's;
going faster needs the policy to know its drone (loose ends 70 and 77: PX4's
hover thrust estimate as an observation, and a teacher timed for each drawn
drone), a phase of its own, not part of the demo.

Plan of steps (each: tests green, ruff clean, commit + push):
1. ✅ **How a lap ended after the finish**: the environment says which laps
   crossed the last gate and when (`crossed`, `crossing_time` in its info);
   `fly` counts every gate of a lap that crossed it and takes the last
   gate's time from the environment when the lap ended in the step that
   crossed it; `training.endings` counts the laps that crossed the finish
   and then crashed (`crashed_after_finish`) or did not stop in time
   (`timeout_after_finish`); the training's log has both columns (within
   its crashes and time-outs), a drawn evaluation keeps each drone's ending
   (`DrawnEvaluation.endings()`), `train_realism`'s measures and the
   survey's CSV say them (`*_crashed_after`); the viewer colours them apart
   (pink: crashed after the finish; lilac: did not stop; its summaries'
   `after_finish`, `playback.ending`) and charts the crashes after the
   finish. Recordings written before read the same way (a crash with every
   gate crossed). Seen at once: the copy of `taller train`'s first update
   (X500, first course) crashed 17 % of its drones after the finish; the
   Iris's survey policy leaves 6 of 256 that do not stop in time. Tests
   (9 Python, 1 node). Checked by breaking the code (18 mistakes): 17 made
   a test fail; the crossing time taken from the referee's lap time
   survived: the same by construction (before the stop rule replaces it,
   the lap time is the crossing's). Two mistakes first survived (the gates
   and the last gate's time of a lap that crosses and ends in one step):
   a test of their own (5 ms to stop, four physics steps per command).
2. ✅ **The survey in parallel, with laps** (loose end 78):
   `examples.teacher_survey` flies the teacher and the copy of every course
   `--workers` at a time (a pool of processes started with "spawn", one
   thread of linear algebra each), then PPO on the first `--train` courses
   one at a time over the workers; the CSV in the courses' order; every
   course keeps its laps (`--laps`, 8): `1_teacher`, `2_copy` (and
   `copy.npz`, in its world), `3_ppo` (PPO's evaluations). Measured here:
   two courses on two workers in the time of one (~30 s). Tests: a run on
   two workers equal to one course flown alone (1e-12); the stages, the
   laps, the copy's world; PPO's stage; refusals. 8 mistakes, 8 caught.
3. ✅ **The planned path in the viewer**: `CoursePath.polyline` (points
   every 5 cm of arc length, both ends); recordings keep a path per course
   (`paths`, optional in the file, older readers skip it); `train(...,
   path=...)` keeps it in every evaluation's recording
   (`train_realism --teacher`, the survey, `taller train`); the viewer draws
   it dashed (t to hide it); the preview draws it and says its length and
   the schedule's lap time for the weakest drawn drone (X500 18.7 m, 6.55
   s; Iris 18.8 m, 5.73 s on the first course: phase 16's numbers), or the
   planner's refusal; looked at in headless Chrome.
   `schedule.teacher_schedule` (the teacher's, moved out of `AutoTeacher`)
   and `schedule.plan_words`. Tests (5 Python, 1 node). 11 mistakes, 11
   caught.
4. ✅ **`python -m taller train <course> <drone>`**: the files checked (or
   not trained, said), the path planned (or refused, said), the teacher on
   256 drawn drones (64 recorded, `1_teacher`), the copy and PPO
   (`picadero.teacher.learn`, 737 280 steps by default, as many workers as
   share the 96 drones and fit the cores; `2_training`), the best agent on
   the same 256 drones (64 recorded together, `3_policy`; `policy.npz` in
   its world), the commands to watch it and fly it through PX4; never over
   an earlier run. The teacher's recipe moved to `teacher.learn` (its
   constants with it, `MEASURE_SEED` too), and `train_realism --teacher`
   and the survey call it (the survey's PPO now has the overrun penalty
   `train_realism` had: loose end 79). Measured here: one update, 0.6 min
   with two workers (the teacher 97.3 % in 6.84 s, as in phase 16). Tests
   (9). 10 mistakes, 10 caught.
5. ✅ **The demo**: `tribuna.film` (the viewer at `/?film` draws nothing by
   itself; `window.tribuna.film(dt, view)` steps its clock with the film's
   camera; Playwright with the computer's Chrome or Edge photographs it;
   ffmpeg joins the pictures) and `examples.demo`: two cards, the preview
   with the teacher's path, the teacher on 64 of the 256 drawn X500s, the
   policy on the same drones (from the room, then from above the first),
   the X500 on a random course, the Iris on the first course, a last card;
   every number measured as it is filmed. The policies are the author's
   (`policies/teacher_*.npz`, read from his computer); measured again here,
   the same numbers to the last digit (98.8 %, 6.83 s, 13.7 cm; 97.7 %,
   7.63 s; 96.9 %, 5.92 s). 2041 pictures in 5.5 min here; 68 s of video
   (9 MB) and a loop of the policy's shot (7 MB). Tests (7, one in a real
   browser, skipped without Playwright). 6 mistakes, 6 caught.
6. ✅ **Close the phase**: the README rewritten as the project's page (the
   loop, try it, your own files, how it works, results with where each was
   measured, limits, layout, every example), this document.
Tests: 1361 in Claude's workspace, ruff clean (1328 at its start).

**Phase 18 — done: a new interface and real 3D models.** Agreed with
the author (December 2026; he took Claude's recommendation on every
choice). The viewer's page is rebuilt on public, widely used libraries:
React 19 with react-three-fiber and drei over three.js, Mantine for the
interface, compiled with Vite; the compiled page lives in the repository
(Jineta runs without Node.js; changing the page needs it, LTS on both
computers). Written in JavaScript, not TypeScript (one new language at a
time; the logic is tested). Python's side (`tribuna/server.py`'s API)
does not change. Drones are drawn from real glTF models: the X500 from
PX4-gazebo-models (main at e5997f4, the commit its physics numbers come
from; BSD-3, Rudis Laboratories), Collada and STL there, converted and
simplified (its frame alone is 179 000 triangles; 64 drones must stay
light); the Iris from PX4-SITL_gazebo-classic (main at 9a5f626), whose
repository has no licence file and whose `package.xml` says BSD (noted:
loose end 88); a drone with no model is drawn from its file's shape, as
before. The demo was filmed again after step 4.
`taller train`'s default steps, continuous progress, `--overwrite` and 8
against 16 workers go to phase 19 (loose ends 81, 85, 87), with Claude's
recommendation: ~3 M steps by default and a warning when the policy
finishes fewer drawn drones than its teacher.

Plan of steps (each: tests green, ruff clean, commit + push):
1. ✅ **Foundations**: `tribuna/app/` (Vite 8.4.4, React 19.3.1,
   react-three-fiber 9.8.2, drei 10.7.9, Mantine 9.9.1, three.js 0.187.0
   as before; exact versions in `package.json`, every package locked in
   `package-lock.json`; `node_modules/` ignored, ~250 MB), compiled to
   `tribuna/web_next/` (index.html, `assets/page.js` 1.2 MB, 0.34 MB
   compressed, `assets/index.css`; fixed names, so a rebuild changes the
   same files; the build is the same byte for byte when run twice; Git
   shows it as generated, with no diff: `.gitattributes`), served by
   `python -m tribuna <path> --next` (`server.WEB_NEXT`, `start(...,
   web=...)`) while the old page stays the default. The page: a Mantine bar
   with the course's name (or "Waiting for the first recording…") over the
   first recording's course in NED (camera up -z, the server's overview
   camera), from the same API. The build writes `build.json`, the SHA-256
   of every source (Windows line ends read as "\n"), and a test computes
   them again: a source changed, added or removed without `npm run build`
   fails pytest by name. `npm run dev` serves the page with instant
   reloads, its `/api` asked of a viewer on port 8765. The gate numbers
   are sprites drawn in the scene, as before: drei's `Html` lost the first
   label (its element is mounted before the canvas has its place in the
   page, and moving it clears it), and a sprite is in a film's pictures.
   `playback.js` joins the new page in step 3, where it is used. Looked at
   in headless Chrome. Tests (7: the build matches its sources; packages
   pinned and locked; the compiled page whole; the server sends it and
   the same API, the old page still the default; `--next`; in a real
   browser, the course drawn in NED with the server's camera and no error
   on the page). 13 mistakes, 12 caught; the camera not placed by the
   overview survived: the same by construction (the canvas starts there).
   Two older tests' stand-ins for `start` take the page's folder too.
   1368 tests in Claude's workspace.
2. ✅ **3D models**: `python -m tools.drone_models --x500
   <PX4-gazebo-models> --iris <PX4-SITL_gazebo-classic>` (trimesh,
   pycollada and fast-simplification, only to make them again: not in
   `requirements.txt`) writes `tribuna/models/`: `x500.glb` (20 681
   triangles, 0.56 MB), `iris.glb` (26 382, 0.39 MB), `models.json` (each
   model's source at its commit, licence, rotors, spins, propeller radius,
   triangles) and the X500's licence; the same bytes when run twice. Every
   SDF visual placed by its link's and its own pose and scale, turned to
   Jineta's body axes (FRD from the drone file's centre of mass: a half
   turn about x, no mirror); a node `frame` and a node `rotor_<k>` per
   rotor at its hub (PX4's motor order), holding its propeller and motor
   bell in its own axes, so turning it about z spins it. The .glb is in
   FRD metres, not glTF's usual y-up (it goes under the drone's body).
   Simplified by quadric decimation, then by vertex clustering (cells up to
   4 mm) where that stalls (it keeps open edges: the X500's propellers
   stopped at 7 172 of 10 454 triangles whatever the setting; pyfqmr got
   there by flattening them to half their thickness); the Iris's body at
   24 000 (at 10 000 its arms were faceted). Plain colours: the Collada
   materials' (the carbon fibre, a texture there, dark grey), Gazebo's
   DarkGrey and Blue for the Iris (blue propellers in front, as Gazebo
   draws it), near black for the X500's propellers (STL, no colour). The
   script refuses a model whose rotors or spins are not the drone file's.
   Looked at in headless Chrome from four sides (front, top, side, below).
   Measured: the X500's drawn propellers reach 0.147 m (its file 0.140 m,
   the collision box's), the Iris's 0.1295 m and 0.1331 m (its file 0.128
   m); the X500's foam pads 2 mm below its file's contact points, the
   Iris's legs 11 mm below the bottom of its Gazebo collision box (loose
   end 89). `tribuna.models`: the catalogue, `model_for(shape)` (a model is
   chosen by the drone's shape, rotors within 1 mm and the same spins,
   since a recording keeps the shape, not the name: recordings made before
   find their model; any other drone is drawn from its shape), and a
   reader of .glb files with NumPy (nodes placed by translation only; one
   turned or scaled is refused). The server's `/api/drone` names the model
   (`model: {file, name}` or null) and `/models/<file>` sends it, from
   either page, nothing outside the folder. Tests (12: the catalogue's
   sources and licences; rotors and spins against the drone files;
   propellers centred on their hubs, flat, their radius; the landing gear;
   triangles and size; the choice by shape; the reader's refusals; the
   server). 15 mistakes, 14 caught (two of them by the script's own check
   as well); the children's offsets not added survived: the same by
   construction (every mesh sits at its parent node's origin). 1380 tests
   in Claude's workspace.
3. ✅ **The whole viewer** in the new page: everything the old page does.
   `feed.js` (the server's run, as before), `engine.js` (the drones, their
   paths up to where they are, the earlier recordings' first laps as
   fading trails, crash marks, the teacher's dashed path, the camera:
   the room fitted in the space the panels leave, following the first
   drone at 3.5 m; three.js objects placed every frame, outside React: 64
   drones redrawn through React 60 times a second would be waste),
   `store.js` (the view's switches), Mantine's panels read a few times a
   second: the bar (Tabler icons, sliders for the recording and the lap
   clock), the laps (the words, a summary of how they ended with the mean
   lap time, every lap in a list that scrolls: loose end 86), the charts
   (Recharts: the log's shares of endings and lap time against the steps,
   a dot per recording, a dashed line at the one played; hovering shows
   the numbers, a click plays the recording nearest; none in a preview),
   the keys. Every drone a copy of its model (its meshes shared), its
   propellers turning while its lap flies (40 rad/s as drawn: a real one
   aliases; counter-clockwise from above is a negative turn about z,
   down), still when standing; a drone with no model drawn from its shape.
   `/api/drone` gives the rotors' spins. `playback.js` is imported from
   the old page as it is (in `build.json` too). New packages:
   @tabler/icons-react 3.60.0, recharts 3.11.3 (and react-is, its peer);
   the page is 1.8 MB (0.5 MB compressed). `tests/swarm_run.py` writes a
   made-up run for the tests (64 laps per recording through the first
   course's gates, every ending, a log; nothing flown). Looked at in
   headless Chrome: the run whole, following a drone, the second
   recording with its trail and crash marks, no panels, the preview of
   both drones close up with their spheres. Seen there: the thin line
   rising from a standing drone is the teacher's path (its take-off), not
   a fault. Tests (4 in a real browser: 64 drones with their model, placed
   and turned as the recording's samples at a seek, propellers' turn and
   direction, the summary's counts, the list scrolling inside the window;
   the keys h, t, g, →, p and a click on a chart; a preview and a drone
   with no model; the course test of step 1 with the fitted camera). 16
   mistakes, 16 caught (the drone with no model drawing nothing survived
   first: the drawn parts are counted now). Not measured: how fast 64
   models draw on a real graphics card (here only a software one). 1383
   tests in Claude's workspace.
4. ✅ **Preview and film; the new page is the page**: Vite compiles to
   `tribuna/web/`; the old page (`viewer.js`, `style.css`, the copy of
   three.js in `vendor/`), `tribuna/web_next/`, `server.WEB_NEXT` and
   `--next` removed; `playback.js` moved unchanged to `tribuna/app/src/`
   (its node tests import it there; their three.js test takes three.js
   from the page's packages, skipped without `npm ci`, and pytest says
   so when the packages are there and it was skipped). The build writes
   `tribuna/web/LICENSES.txt` (Vite's `build.license`: the licence of
   every package bundled into the page, 43 of them; three.js, React,
   Mantine and Recharts are MIT). The preview was already there (step 3).
   The film (phase 17) as before: at `/?film` no panels and the canvas's
   loop stopped (`frameloop="never"`); `window.tribuna.film(dt, view)`
   ticks the engine by dt, puts the camera at the view, draws one picture
   (react-three-fiber's `advance`) and says whether the drones and the
   course are drawn; `state.player`, `showPlan`, `showHitbox` as the old
   page had them, so `tribuna.film` and `examples.demo` do not change. A
   short film of the made-up run looked at (the caption, the brand, the
   film's camera, the shot's start). The vite dev server also forwards
   `/models`. Tests (1 new in a real browser: the film steps the page
   itself; the old page's file tests rewritten for the compiled page: its
   script as JavaScript, its licences, nothing outside it; the test that
   every file the old page imported was there removed: Vite bundles them,
   and the page's own test checks it whole). 9 mistakes, 7 caught; two
   survived, both a second guard: the canvas's loop left running in a film
   (the engine does not tick itself while filming: the same pictures), and
   the film said ready before React had drawn the course (a race the
   tests cannot make: the course was always drawn first). 1381 tests in
   Claude's workspace (the two of `--next` and the old page's imports
   gone).
   **The demo filmed again** with the new page (asked for by the author
   right after this step, ahead of step 5): `python -m examples.demo` as
   it was, nothing changed in it; the numbers measured as it films are
   phase 17's to the last digit (the teacher 97.3 %; the policy 98.8 % in
   6.83 s; the random course 97.7 % in 7.63 s; the Iris 96.9 % in 5.92 s).
   2041 pictures in 15.7 min in Claude's workspace (5.5 min with the old
   page: 64 real models drawn by a software graphics card); 68 s of video
   at 1280x720 and 30 pictures a second (11.4 MB, 9.0 MB before) and its
   loop of the policy's shot (7.0 MB, 6.7 MB before), in `docs/demo/`.
5. ✅ **Ready for the app, and close the phase.** Mantine's `AppShell`
   holds the bar and the main view. `python -m tribuna` opens `#/run` for
   folders, replays and recordings, `#/preview` for a course. Run keeps
   the transport, sliders and charts. Preview gives the standing drone
   buttons for its spheres, the teacher's path and the whole room. Both
   keep the mouse, view keys and the list that scrolls. A bare or unknown
   address takes its screen from the first poll, even for an empty run.
   Changing the hash or going Back or Forward leaves the feed open. A
   screen that needs another source links back to the one open here.
   The film at `/?film` still steps the scene itself, outside the shell.
   No changes to the HTTP API, the recordings, training or physics.
   Two of step 3's browser tests read the previous frame on this machine
   at `a540ece` (the seek and the trail after changing recording). They
   now wait for the requested frame and still check the same numbers.
   Two more browser tests cover addresses, navigation and a run that
   arrives late. The launcher test checks both screen addresses too.
   Returning to a loaded course used to aim the new camera at the
   origin. Attach it before fitting the room. A quick chart click
   could read the previous pointer position while a frame was busy.
   Recharts now processes those events as they arrive. The build is
   repeatable byte for byte and includes 50 package licences.
   Six deliberate faults in a separate copy, six caught (the two launch
   addresses, a stale build, a missing header, the old camera timing and
   playback controls in Preview). 1383 tests passed in Codex's Linux
   workspace with Chromium, including the 20 Node checks as one test.
   Ruff clean. WebView2 on Windows remains for the author's computer.
   README and DESIGN updated. The native menu belongs to phase 19.

**Phase 19 — done. Jineta as a Windows program.** Plan agreed with the author
after phase 18 (`b5441a7`). The eleven decisions are in section 6. The
goal is to open `Jineta.exe`, choose or write a drone and a course, check
and preview them, train a policy, watch it learn, compare it with its
teacher and reopen the run, all in one window and offline.

Agreed steps, in order (section 8 applies to each). Mark a step ✅ only
after checking it. Discuss and record any change to the plan.
Checks below refer to the development environment. The native menu in
step 4 and the Windows work in steps 9 and 10 need the target PC.

1. ✅ **Training progress and measurements.** Report the stages of
   `taller train` and every PPO update, including updates between
   evaluations. Keep the agent's own step count. Check that the progress
   and chart use the steps actually run, including when the copy wins
   and the final measurement adds no training steps. Check old runs too.
2. ✅ **Training settings and results.** Share the presets and defaults
   between the command line and the app. Compare the teacher and the
   chosen policy on the same measuring drones. Test the warning when
   fewer finish and stop, a tie and a run where none finish. Keep the
   training recipe in `picadero.teacher.learn`.
3. ✅ **Files and runs.** Separate user files from installed resources,
   keep a permanent run summary, offer a new numbered folder and add
   `--overwrite`. Test successful replacement, refusals, cancellation
   and failure without losing an earlier run or mixing recordings.
4. ✅ **The desktop app.** Start `estribo` with a single pywebview window,
   native menu, Home and navigation in the existing Mantine AppShell.
   Check the menu actions and recent files, including a file that moved.
5. ✅ **The viewer in the app.** Switch between sources in the same window.
   Check that a late reply from the previous source cannot change the
   new view. Keep the standalone viewer, `#/preview`, `#/run`, browser
   history, live updates and the film at `/?film` working.
6. ✅ **Builder.** Create files from templates, open, edit, save and check
   YAML, then preview the selected pair. Check error locations, a drone
   that does not fit, a path the planner refuses and a drone with a
   relative PX4 parameter file. Typing must leave viewer shortcuts idle.
7. ✅ **The training process.** Start one training independently of the
   window. Test a second start, worker failure, orderly cancellation
   and closing the window during training. Keep partial results and
   check that all workers exit.
8. ✅ **Training in the window.** Configure a run, watch its progress and
   laps live, stop it or inspect the final comparison. Check that the
   window stays responsive while viewing another source, the saved
   report reopens and the exported policy retains its world.
9. ✅ **Windows executable.** Build a portable PyInstaller folder and zip
   it. Check WebView2, resources, licences, native dialogs, startup and
   a training with multiple workers on Windows without a development
   environment. Verify that workers do not open extra windows. (Built and
   used on the author's computer, which has Python; one without it: loose
   end 92.)
10. ✅ **Validate and close.** On the author's Windows computer, compare
    4, 8 and 16 workers, settle the automatic choice from the measurements
    and check the whole workflow, including 64 drones in the live viewer.
    Record results and limits, update the README and this document
    (roadmap, conventions, architecture, decisions, state and loose ends)
    and refresh the Project copy as in section 8.

Tests: 1427 in Claude's workspace, ruff clean (1383 at its start). The ten
steps were written by another assistant (ChatGPT) and reviewed by Claude;
the review's changes and measurements are in section 6. What was not tried
on Windows is loose end 92.

Outside this phase are a graphical 3D editor, concurrent trainings, a
queue, exact pause and resume, an installer and automatic updates. Keep
the physics and learning algorithms unchanged. Thrust as an observation
belongs to phase 20 and the first real drone to phase 21 (24 since then).

**Phase 20 — done: the drone's thrust as an observation.** Plan agreed
with the author (December 2026; he took Claude's recommendation on every
choice; section 6). A policy cannot tell which drone it flies, so every drone
flies the weakest one's lap (loose ends 70, 76, 77). It gets its drone's hover
thrust (the normalised thrust that holds it up: mass, propellers and battery in
one number), and the teacher times the path for each drawn drone.

Measured before the plan, in Claude's workspace (the X500 and the Iris on the
first course, the stop included, 256 drawn drones, seed 12345, the teacher
alone; scripts not kept):
- PX4's estimate does not reach a companion computer: no MAVLink stream sends
  `hover_thrust_estimate` (read in PX4 1.14.4, 1.15.4, 1.16.0, 1.16.1, 1.17.0
  and main at 6b9e70c), nor is it among the topics PX4 gives ROS 2 by default.
  And it would come late: PX4 estimates only above 1 m and calls it valid after
  2 s, in a lap of 5-6 s. `riendas` measures it, before the lap.
- Timed at each drone's own limit the teacher crashes: 0-16 % of the X500s
  and 2-79 % of the Iris finish (96 drones of one thrust each). The strong
  drones are safe today because they have thrust left to correct with.
- With a reserve of the thrust kept from the schedule, no drone slower than
  today, and the thrust known with +-3 %:
  | | X500 | lap | strongest third | Iris | lap |
  |---|---|---|---|---|---|
  | today | 97.3 % | 6.84 s | 6.62 s | 93.8 % | 5.92 s |
  | 20 % | 95.7 % | 6.58 s | 6.17 s | 93.4 % | 5.80 s |
  | 15 % | 93.4 % | 6.23 s | 5.59 s | 91.8 % | 5.62 s |
  | 12 % | 87.5 % | 6.01 s | 5.35 s | 91.8 % | 5.51 s |

What success is (agreed before building), against the policy of phase 16
(`policies/teacher_x500_first.npz`) on the same 1024 drawn drones: at most 1
point fewer that finish and stop; at least 0.4 s less on average and 0.8 s in
the strongest third; a strong drone told it is weak slows down (or the policy
does not use the number); the Iris and the random courses at most 2 points
worse on average; the thrust measured through the stand-in within 3 %.

Plan of steps (each: tests green, ruff clean, commit + push):
1. ✅ **The observation**: `Realism(hover_thrust_error=0.03)` puts the drone's
   hover thrust last in what the policy sees, as measured before the lap: the
   true one (`CourseEnv.hover_thrust`, from the drone's drawn mass, thrust
   coefficient and rotor speed) with an error drawn uniformly in +-3 % every
   episode and held during it. None (the default) is every environment as
   before. An agent keeps it (its world, and `hover_thrust` in its info), and
   `riendas.observation` builds the same numbers. The error is drawn after
   everything else, so the drones drawn from a seed are the same with it. The
   five policies of `policies/` fly 12 drones each bit for bit as at
   `2640aee`. Tests (15): a drawn drone given its hover thrust neither climbs
   nor sinks; the X500's by hand; the draws; the observation; an agent's
   world, also one written before. 19 mistakes, 19 caught.
2. ✅ **The family of schedules** (`schedule.ScheduleFamily`,
   `teacher_family`, `DroneSchedules`, `scheduled_thrust`, `thrust_span`,
   `RESERVE` 0.175): the path timed for 5 thrusts evenly spaced from the
   weakest drawn drone's to the strongest's less the reserve (about 2 s in
   all), and any drone's schedule mixed from its two neighbours', in v^2 and
   the speeding up with the same weights: v^2 changes by 2 u ds, a linear
   relation, so the mixture is a schedule too, and the thrust's limits are
   convex, so it stays inside them. Measured on the first course and two
   random ones, both drones, 12 thrusts each: at most 0.5 % slower than the
   drone's own fastest schedule, never faster (with 7 thrusts, at most 0.0014
   m/s^2 outside its budget: the rotors' drag goes with v, not v^2). A drone
   is timed for all but the reserve of its thrust, never for less than the
   weakest's: none is slower than before. Tests (13). 19 mistakes: 18 caught;
   the strongest drones given their weaker neighbour's schedule survived, and
   the comparison with the exact schedule now covers them.
3. ✅ **The teacher for each drone** (`AutoTeacher` where the environment
   shows the hover thrust): from the measured number alone, each drone's own
   schedule and the mass its loops work with. Without the hover thrust, or
   with one schedule given, it is phase 16's bit for bit (48 drones of each
   file). Measured in Claude's workspace, the teacher alone, the stop
   included, 1024 drawn drones (seed 777), +-3 % of error:
   | | finish and stop | lap | weakest, middle, strongest third |
   |---|---|---|---|
   | X500, before | 96.2 % | 6.82 s | 7.11, 6.78, 6.60 s |
   | X500, 15 % | 95.4 % | 6.23 s | 7.08, 6.19, 5.51 s |
   | X500, 17.5 % | 96.0 % | 6.41 s | 7.11, 6.51, 5.71 s |
   | X500, 20 % | 95.8 % | 6.58 s | 7.10, 6.72, 5.98 s |
   | Iris, before | 93.6 % | 5.89 s | 6.02, 5.88, 5.77 s |
   | Iris, 15 % | 99.4 % | 5.65 s | 6.07, 5.61, 5.27 s |
   | Iris, 17.5 % | 99.3 % | 5.73 s | 6.08, 5.76, 5.36 s |
   | Iris, 20 % | 99.5 % | 5.82 s | 6.08, 5.87, 5.50 s |

   And on 21 courses, the first and the survey's 20 random ones (128 drawn
   drones each, seed 12345; mean share that finishes and stops, mean lap):
   | | before | 15 % | 17.5 % | 20 % |
   |---|---|---|---|---|
   | X500 | 95.7 %, 6.30 s | 91.7 %, 5.74 s | 94.6 %, 5.94 s | 96.4 %, 6.14 s |
   | Iris | 91.2 %, 5.43 s | 89.7 %, 5.14 s | 90.7 %, 5.26 s | 91.6 %, 5.36 s |

   15 % was enough on the first course and not on the others, so the reserve is
   17.5 %, inside what was agreed: within 2 points of before on both drones.

   Two things found by flying it:
   - a fault of phase 16's teacher: a drone that braked early after the finish
     found itself short of its place of rest with a schedule still moving,
     sped up again and hit the wall behind the last gate (63 of the 1024 Iris
     before, 49 X500s at 15 %). Past the finish it now never speeds up: it
     brakes from the speed it has to the same place (0 of either). The teacher
     of before keeps the fault, to stay the one the earlier numbers are of
     (loose end 93);
   - a weak drone asked for all the thrust it needs keeps up with a schedule
     that leaves it no reserve: 59 % of the weakest eighth of the X500s
     finished, against 75 % asked for the average drone's. The mass is never
     more than the average's: the weak fly as before (73 %).
   Tests (8). 21 mistakes: 19 caught; the drag past the finish and the
   anti-windup's mass survived and got their tests.
4. ✅ **Training and measuring**: `teacher_lab` shows the hover thrust
   (`HOVER_THRUST_ERROR`, 3 %), so `taller train`, the survey and the app train
   with it by default; `--no-thrust` (the app: Pace, "The weakest drone's")
   trains as before. Every measure is also by thirds of thrust
   (`training.thirds`: said by `taller train`, kept in the run's summary and
   shown in the app's report), and the plan says the strongest drone's time too.
   PPO's recipe is untouched. Measured in Claude's workspace: Standard trainings
   (2.95 M steps, 1 worker, 15-25 min each), the X500 on the first course, each
   policy on 2048 drawn drones it never flew (seeds 777 and 4242), the stop
   included; one line per seed:
   | | finish and stop | lap | strongest third |
   |---|---|---|---|
   | phase 16's policy (the author's, one run) | 98.9 % | 6.82 s | 6.57 s |
   | as before (`--no-thrust`), seed 0 | 97.0 % | 6.72 s | 6.53 s |
   | as before, seed 1 | 96.8 % | 6.58 s | 6.34 s |
   | with the thrust, seed 0 | 99.0 % | 5.99 s | 5.44 s |
   | with the thrust, seed 1 | 98.4 % | 6.44 s | 5.87 s |
   | with the thrust, seed 2 | 98.0 % | 6.35 s | 5.84 s |
   | with the thrust, seed 3 | 98.6 % | 6.13 s | 5.68 s |

   All four within a point of phase 16's policy, 0.4 to 0.8 s faster on average;
   two of the four (seeds 0 and 3) meet the three measures agreed, the other two
   miss the strongest third's 0.8 s (0.70 and 0.73 s) and seed 1 the mean's 0.4 s
   by 0.02 (loose end 94: how much a seed moves). With 15 % of reserve: 97.2, 99.0,
   99.4 and 98.9 % in 6.12, 6.13, 5.93 and 6.19 s: better on this course, worse on
   others. On five random courses (Quick, one seed, 512 drones each), 94.4 % on
   average against 95.4 % trained as before, 0.5 s a lap faster; the worst is
   random4, 86.1 % against 94.5 % (loose end 97). The Iris on the first course
   (Standard, 15 %, seed 0): 256 of 256 in 5.52 s (phase 16's: 96.9 % in 5.92 s).
   Told a weak drone's thrust, hardly any of the strongest drones finishes, and
   those that do are slower: the number is used, and has to be right. Tried and
   not kept: a crash twice as dear, 99.3 % with one seed and 96.7 % with the next.
   Tests (10). 18 mistakes, 18 caught. The page rebuilt (`npm run build`).
5. ✅ **`riendas` measures the hover thrust** (`riendas/hover.py`:
   `HoverThrustEstimator`, `HoverPilot`, `hover_range`, `check_hover_thrust`;
   `python -m riendas --hover`, then `--hover-thrust N` with the lap). A flight of
   its own: the drone climbs to 1.5 m above the start with its own loops, settles 2
   s, hovers 4 s and lands. Measured twice from the thrust sent and the vertical
   velocity: PX4's own filter (the same numbers as PX4's C++, compiled, over 400
   steps, to 1e-6) and the balance of momentum, which has nothing to tune and is
   the number given; 2 % apart and there is no measure. A policy that sees the
   hover thrust is refused without it, or with one outside what it was trained for
   (0.520 to 0.832 the X500's). Through the stand-in with the lab on (PX4's loop,
   sensors, 20 ms), both drones, from the strongest to the weakest: 0.16-0.25 %
   low (what the floor still pushes at 1.5 m). The stand-in plays a weaker or a
   stronger drone with `--hover-thrust` (its mass changed). Tests (22). 23
   mistakes: 18 caught; the range's error, the filter's sign, the balance's change
   of speed, the start again after a push and the gentle climb survived and got
   their tests.
6. ✅ **PX4 and the documents**: PX4 SITL built in Claude's workspace (main at
   241baa58, SIH as the X500, its mass changed for a weaker and a stronger
   drone). The hover, flown through PX4 itself, against what PX4 estimated in its
   log over the same seconds:
   | SIH's mass | true | `riendas` | PX4's log |
   |---|---|---|---|
   | 1.950 kg | 0.5592 | 0.559 | 0.559 |
   | 2.064 kg | 0.5920 | 0.592 | 0.591 |
   | 2.450 kg | 0.7026 | 0.703 | 0.702 |
   | 2.750 kg | 0.7887 | 0.789 | 0.788 |

   And the lap: a policy trained in Claude's workspace (Standard, seed 0), given
   the measure, **finished and stopped 9 of 9 through PX4**, each drone at its pace
   (1.95 kg 5.0-5.1 s, 2.06 kg 5.2-5.3 s, 2.45 kg 6.3 s, never closer than 12.3
   cm; another one, with 15 % of reserve, 6 of 6): the first policies of the
   project to fly the whole course through PX4.
   Phase 16's touched a gate 3 of 3 times there. `examples.thrust_report`
   measures a policy against one of before on the same drones (the measure agreed,
   and what it does when told a wrong thrust); its tests (4). README,
   `riendas/SITL.md`, `riendas/FIRST_FLIGHTS.md`.
7. ✅ **More drones to copy from** (added in December 2026, agreed with the
   author): the teacher flies 384 drones for its copy where each flies at its
   own pace (`PACED_DEMONSTRATORS`, `demonstrators`), 96 as before with
   `--no-thrust`; PPO's drones stay 96. The author's survey (2 drones, 21
   courses, PPO on 6 with 737,280 steps, 256 drones) had found the X500 far
   below the 2 points agreed, the Iris above:
   | mean of the 6 courses, after PPO | X500 | lap | Iris |
   |---|---|---|---|
   | as before (`--no-thrust`) | 94.3 % | 6.83 s | 91.2 % |
   | with the thrust, 96 demonstrators | 83.9 % | 6.41 s | 93.3 % |
   | the same with four times the steps | 95.6 % | 6.34 s | |
   | with the thrust, 384 (Claude's workspace, 512 drones) | 96.4 % | 6.31 s | |

   The teacher was not to blame (94.0 to 92.6 % over the 21 courses): its copy
   was (81.0 to 76.4 %, 97 to 49 % on random0). The copy alone, 256 drones, mean of
   random0, random2, random4 and the first course over seeds 0 to 2: 78 % of
   96 demonstrators, 85 % of 192, 88 % of 384, for 20 s more. After PPO, with a
   second seed on those four courses: 95.3 % of 384, 86.8 % of 96, 87.1 % as
   before. The Iris, on two courses: random0 96.5 %, random4 81.6 and 85.2 %
   (loose end 98). Confirmed by the author's second survey (below). Tests (1).
   4 mistakes, 4 caught.
8. ✅ **Close the phase**: the author's X500 (seed 0) and Iris kept as
   `policies/thrust_x500_first.npz` and `thrust_iris_first.npz`, the ones of
   before untouched, with a test that they go on flying as measured (2; 5
   mistakes, 5 caught); this document and the README.

What came out (the author's computer, the recipe of step 7). The X500 on the
first course, Standard (2.95 M steps), the same 1024 drawn drones for every line,
seed 12345 (and 777), against what was agreed:
| | finish and stop | lap | strongest third | agreed |
|---|---|---|---|---|
| phase 16's policy | 99.2 % (99.2) | 6.81 s (6.82) | 6.57 s (6.57) | |
| **seed 0, the one kept** | **99.4 % (99.2)** | **6.12 s (6.10)** | **5.61 s (5.58)** | met (met) |
| seed 1 | 98.5 % (98.4) | 6.17 s (6.14) | 5.58 s (5.55) | met (met) |
| seed 2 | 97.9 % (98.5) | 6.26 s (6.24) | 5.72 s (5.69) | 0.3 points short (met) |

The strongest third of seed 0's drones told a weak one's number: 0.55 s slower,
62 % of them finish. Told 5 % wrong, 98.0 to 99.3 % of all finish; 10 % wrong, 88.7 to
98.0 % (seeds 1 and 2: 68 to 81 %). The Iris (Standard, seed 0): 256 of 256 drones
in 5.68 s, never closer than 17.8 cm; on the 1024, 99.5 % in 5.66 s; phase 16's,
trained with a quarter of these steps, 96.5 % in 5.89 s. It gains safety more
than time: 0.23 s, and 0.38 s in the strongest third.

The survey (courses of seed 7, 256 drones, Quick, one training of each):
| mean of the 6 courses, after PPO | X500 | lap | Iris | lap |
|---|---|---|---|---|
| as before (`--no-thrust`) | 94.3 % | 6.83 s | 91.2 % | 5.96 s |
| with the thrust, 96 demonstrators | 83.9 % | 6.41 s | 93.3 % | 5.83 s |
| **with the thrust, 384** | **96.0 %** | **6.39 s** | **93.9 %** | **5.78 s** |

Course by course (first, random0 to random4): X500 96.5, 96.9, 98.0, 99.2, 92.2,
93.4 %; Iris 100.0, 94.1, 97.3, 86.7, 99.6, 85.9 %, worse than before only on
random4 (91.0 %; loose end 98). Over the 21 courses the teacher of each drone's
pace finishes 92.6 % of the X500s (94.0 before) and 89.0 % of the Iris (89.3),
95 % or more on 12 courses (16) and 10 (8); its copy, 91.2 % (81.0) and 88.7 %
(83.8).

Through PX4 (SITL, SIH as the X500, Claude's workspace) the X500's policy measured
the drone and finished and stopped 9 of 9: 1.95 kg in 5.12-5.15 s, 2.06 kg in
5.43-5.47 s, 2.45 kg in 6.44-6.46 s, never closer than 7.9 cm. Through the stand-in
both policies did too (2 of 2 each).

Tests: 1502 in Claude's workspace (1427 at its start), ruff clean. In the last
full run there the one that trains from the app in a browser ran out of its 120 s
on two busy cores; it waits up to 300 s now, and passes with them busy. Not verified:
anything on a real drone, above all how much its battery sags in the lap (loose
end 95).

Outside the phase: loose end 90 (more drones with fewer steps: two changes at
once could not be told apart), a new demo video, a graphical option in the app
beyond what the training needs.

**Phase 21 — the course editor.** Asked for by the author (December 2026): with
no drone to fly, anyone should be able to build, try and train drones on a course
of their own, as in a game (Kerbal Space Program; Setuav/Studio for the drones);
the courses first. The plan was not agreed step by step before building it: Claude
built it whole with the choices of section 6 for the author to try and change.

1. ✅ **Every problem at once** (`campo.course`): `draft_course` (a course still
   without gates), `course_problems` (all that keeps it from being flown; the first
   is the error a file gives, on 60 courses with parts thrown about) and
   `course_yaml` (its file). What is accepted has not changed.
2. ✅ **The editor's questions** (`estribo/editor.py`): the judgement of the course
   being drawn with the drone open in Builder (layout, ways, the drone's room with
   the training's margin, the planner's refusal), the teacher's path, the lap
   times, a random course, the teacher's laps. Measured in Claude's workspace (two
   cores), the first course: judged in 15-30 ms, its lap times in 0.6-0.9 s, 16
   drones flown in 5 s.
3. ✅ **The screen** (`tribuna/app/src/editor/`): `course.js` (the course and its
   history, plain JavaScript), `editor.js` (its state and actions),
   `EditorScene.jsx` (3D: dragging, raising, turning, the part in hand, the
   flight), `CourseEditor.jsx` (palette, fields, problems, keys).
4. ✅ **Tests**: 13 for pytest (4 of the checks, 9 of the editor, one of them building
   a course in a real browser with the mouse, flying it, saving it and reading it
   back; the solids drawn against the signed distances of the collision model) and
   9 in JavaScript. 34 mistakes: 33 caught, 4 of them after getting their tests (a
   bar of a gate too short, a late answer taken for the last one's, a change not
   marked as unsaved, a part dragged on the floor's plane instead of its own); the
   one left, a random course not judged again, never matters in 40 seeds.
5. ✅ **The author tried it on Windows**: it works as it is, nothing to change. The
   phase is closed (loose end 99).

**Phases 22 to 24 — agreed with the author (December 2026): their order, and
what the hangar starts with.** The steps of each are drawn up with him at its
start, as always.

**Phase 22 — the hangar.** A screen of the app where a drone is put together from
parts, as a rocket in Kerbal Space Program, and written as a drone file, so the
checks, the course editor's Fly, the teacher and the training take it like any
other. Quadrotors in X only, five sizes, a short list of parts, each number with its
source. Its plan was drawn up after reading Setuav/Studio (4f812f5, MIT) and agreed
with the author, who took Claude's recommendation on every choice.

What was taken from Studio and what was written here:

| Piece | From |
|---|---|
| LiPo discharge curve (`lipo.json`) and where a cell charged to 4.2 V starts on it | Adapted (MIT; the measurement, SINTEF, CC BY 4.0) |
| Mass, centre and inertia of the whole | Written here in this project's axes; a test holds it to the numbers Studio's own code gives |
| Way of working: parts, properties, a filter, results that follow every change | Followed, not its code |
| Motor and propeller | Written here: `jinete.propulsion`'s model, fitted to the makers' bench tests |
| Catalogue | Written here: setuav-pythrust's motors do not say their source |
| Geometry of a quadrotor, landing gear, hitbox, PX4's gains, drone file, 3D screen | Written here |

1. ✅ **Masses** (`guarnes/solids.py`): boxes, tubes and propellers as textbook solids,
   and the parallel axis theorem. Tests: a dumbbell, a box cut in two, four motors in
   X, and four parts off the centre through Studio's code (equal to 1e-8). (18)
2. ✅ **Motor, propeller, battery** (`battery.py`, `powertrain.py`): the winding's
   resistance alone gives 14 to 29 % too much speed at full throttle, so the
   resistance is the one of the bench's full-throttle row (2.3 to 3 times the
   winding's) and the rows at part throttle check it: within 17 % in speed and 9 % in
   thrust from half throttle up. The battery sags under the four motors together.
   X500 V2 with a 4S 5 Ah: 16 to 21 min of hover worked out, about 18 by its maker.
   (8 and 34)
3. ✅ **Catalogue** (`catalog.yaml`): 5 frames, 7 motor-propeller pairs, 7 batteries, 2
   loads, the autopilot, and 5 drones to start from.
4. ✅ **PX4's gains and the motors' lag** (`tuning.py`): the loop's linear part, step by
   step at 100 Hz; the largest P that keeps a gain margin of 3 and a phase margin of
   50 degrees. Checked against PX4's own controller run with its gains turned up:
   it breaks within 8 % of the margin worked out, on the five drones and the Iris,
   about the three axes. (35)
5. ✅ **The drone file** (`build.py`): gear, hitbox, gains, ranges and the recipe to
   open it again. The X500 loaded to the weight of PX4's model has its inertia within
   7 % in roll and pitch and 21 % less in yaw. (69)
6. ✅ **The hangar's questions** (`estribo/hangar.py`): the drone judged in 33 to 68 ms
   in Claude's workspace, so the numbers follow a part while it is dragged.
7. ✅ **The screen** (`tribuna/app/src/hangar/`): `recipe.js` (the drone as data),
   `hangar.js` (state and actions), `HangarScene.jsx`, `Hangar.jsx`. (13 with
   step 6, one of them building, saving and flying a drone in a real browser with the
   mouse, and 5 in JavaScript.)
8. ✅ **Fly and train, one of each size** (Claude's workspace, two cores, first course,
   Quick, seed 0, 256 drawn drones; 156 to 204 s each):

   | Drone | Weight | Thrust / weight | Motor lag | Teacher | Policy |
   |---|---|---|---|---|---|
   | 5 inch | 0.578 kg | 9.90 | 27 ms | 256, 5.00 s | 256, 4.95 s |
   | 7 inch | 1.340 kg | 6.51 | 35 ms | 256, 5.29 s | 256, 5.23 s |
   | 10 inch | 1.752 kg | 3.10 | 99 ms | 246, 6.69 s | 244, 6.68 s |
   | 14 inch | 2.488 kg | 3.30 | 44 ms | 256, 6.36 s | 256, 6.27 s |
   | 15 inch | 3.244 kg | 2.83 | 94 ms | 247, 6.79 s | 254, 6.76 s |

   The 5 inch was the one in doubt: it stays. Those of 10 inches that fail cross the
   finish and do not come to rest: they are the ones drawn with the slowest motors
   (the third over 1.2 times the estimated lag finishes 87 %, the others 100 %).

59 deliberate mistakes: 46 caught at once, 10 after getting their tests, one on a
line that did nothing (taken out), 2 equivalent (a search that would stop later at
the same P; a ref no part has).
Tried by the author on Windows (loose end 101).

**Phase 22b — parts that look like what they are** (asked for by the author, December
2026). The hangar draws a drone as grey tubes and boxes, and the other screens draw
it as a generic one. Agreed with him:

- **Shape before texture.** What makes a part look real is its geometry; a carbon
  weave on a plain cylinder still looks like a cylinder.
  - Frames: cut carbon plates, standoffs and screws on the 5 and 7 inch; tubes of
    woven carbon with their clamps on the large ones. Openings (his triangles) where
    the frame in the catalogue has them: no invented trusses, or the drawing would
    stop being that frame.
  - Motors: a bell with its windows, copper windings, the shaft.
  - Propellers: twisted blades with a real section, two or three as the model has.
  - Battery with its wrap, leads and connector; Pixhawk; Jetson with its heat sink.
- **The parts are made by code**, from the sizes in the catalogue, not downloaded
  from each maker: light, they follow any size, and no licence to clear.
- **Only the drawing changes.** Weight, inertia, hitbox and flight stay as they are,
  and tests say so. A part is drawn within the size its physics has.
- **The same drone everywhere**: the hangar, the course editor's Fly, the preview,
  the viewer and the films. **A light version when there are many**: 64 drones are
  drawn at once (phase 18), and must stay as smooth as now.
- What a colour says is kept: chosen in steel, wrong in red, and the propellers'
  sense of turning. The interface around stays sober.

Steps, approved by the author, who liked a first trial of a motor, a propeller and an
arm before any of it was written (and chose the makers' colours):
1. ✅ **What a drone is made of, for whoever draws it.** `Drone.build` (it was read and
   thrown away), `DroneShape.build`, `guarnes/look.py`: the parts go with the drone to
   the hangar, the editor, the preview, an agent's world and the recordings.
   Recordings made before open, with the generic drone. The five drones' files are,
   number for number, those of phase 22 (`tests/data/hangar_builds.json`).
2. ✅ **Motors and propellers** (`parts/rotor.js`): bell with its windows, magnets, a
   coil round each tooth, a threaded shaft; blades of a NACA section twisted by their
   pitch, tan = pitch / (2 pi r), the two senses. A blade of that shape, in its
   material, weighs 76 to 101 % of what its maker says.
3. ✅ **Frames** (`parts/frame.js`). Their openings, from the makers: the Source One's
   measured on TBS's own plans (github.com/tbs-trappy/source_one, tag v5; the project
   is GPL, so its sizes are used, its files are not here and the outlines are drawn
   anew); the X500's, the Tarot's and the X650's from their pictures and Holybro's
   drawing.
4. ✅ **Battery, Pixhawk, speed controllers, Jetson, a load of one's own**
   (`parts/boards.js`), each inside its size. A chosen or a wrong part keeps its
   shape and takes the colour that says so.
5. ✅ **As much detail as there is room for** (`parts/drone.js`, `detailOf`): about
   100 000 triangles a drone looked at closely, 25 000 one of a few, 5 000 (one mesh
   the body, one each rotor) when there are more than four; the first drone always
   close. Time a picture in Claude's workspace (no graphics card, 1280 x 720), against
   as many of the X500's model, which is how smooth the viewer was:

   | Drones | X500's model | 10 inch, from its parts |
   |---|---|---|
   | 1 | 30 ms | 41 ms |
   | 16 | 87 ms | 67 ms |
   | 64 | 250 ms | 145 ms |

   A training of the 10 inch (first course, one update) keeps its parts in every
   recording; its teacher finishes 246 of 256, as in phase 22.
6. The author tries it on Windows, on his graphics card (loose end 107).

29 new tests, one of them the 44 of the shapes in JavaScript. 53 deliberate
mistakes: 48 caught at once, 4 after their tests were made stronger, one on a line that
did nothing (taken out).

**Phase 22c — loose ends** (agreed with the author, December 2026). Short, and before
the library, which will have the X500 in it. The list in section 7 has about eighty
entries, and most are not tasks:

1. **The X500 that slides on the floor** (105): its slip speed changed, and the
   policies kept flown again with the new file. If one flies worse, the author
   decides before anything is replaced.
2. **The drones of slow motors that do not come to rest** (106): a stop, or gains,
   that depend on the lag; the five sizes measured before and after.
3. **The numbers of the catalogue that phase 22b found wrong** (108 to 110; the author
   agreed to leave them for here): where a racing motor's propeller is, the Source
   One's arms and plates, the X650's legs. They change what flies, a little: the five
   sizes measured before and after.
4. **The list put in order**, each entry in one of three places: to do, with its
   phase; waits for the real drone, all in phase 24; and known limits, accepted, in a
   list of their own. Numbers are kept, as other entries name them.
5. Whatever small ones the sorting finds worth doing: proposed to the author, not
   added on the way.

**Phase 23 — the library.** Real drones as drone files, every number with its
source, to fly, compare and open in the hangar. What a maker does not publish
(inertia, motor lag) is estimated as the hangar does it, and said so.

**Phase 24 — the first real drone.** What phase 21 was until December 2026, with
nothing changed but its place: `riendas/FIRST_FLIGHTS.md`, loose ends 92 and 95.
Phase 22 adds two: the motors' lag, to be measured (102), and the gains of PX4, to be
flown (103). Where it flies, and what tells it where it is, are still open (54).

## 6. Decision log

Phase 22b (parts that look like what they are; the first two the author's):
- **The makers' colours**, not grey: the interface stays sober, the drones have the
  colour. The X500's blue joints are near the steel of a chosen part, which is told by
  the whole part turning lighter.
- **PX4's models stay** for the bundled X500 and Iris: they are those vehicles' own.
- **A propeller held by a nut is drawn on its motor**, 14 to 15 mm under where the
  physics has it (108). It and the speed controllers of the 5 and 7 inch, drawn 6 mm
  up on the plate that holds them, are what is drawn away from its numbers. The
  numbers are corrected in 22c, not here: this phase changes only the drawing.
- **Drawn at the size the physics has** where the real part and the catalogue differ
  (109, 110): the Source One's plates 5 % smaller, the X650 on the shorter legs. What
  has no size there (an arm's head, joints, a battery's leads) has the real one's.
- **The look is worked out from the parts, not kept in the recording**: a better
  drawing reaches old recordings, and a file stays small.
- **Its own light.** Metals reflect a room with four lamps, worked out by code and
  given to the parts alone, so the courses look as they did.
- **One trap of three.js to remember**: its `toCreasedNormals` takes points nearer
  than 1 cm for one. A motor came out faceted; the shapes are compared in units of
  10 micrometres.
- **`.gitignore` ignored `parts/`** (a line of its Python template), and with it
  `tribuna/app/src/parts/`: everything passed in the working copy, and a clean copy of
  the commit did not have the files. Seen because the whole test run is done on such a
  copy; the line has its exception now.
- Kept out: decals and brands, the cameras and antennas the catalogue does not have,
  the X500's rails and the X650's upper plate (a battery or a load would cross them).

After phase 22 (agreed with the author, December 2026):
- **Realistic parts come before the library** (22b, his idea): the library's drones
  are drawn with the same parts.
- **They change one decision of phase 18**, "plain colours, no textures": it was
  taken so that 64 drones could be drawn at once and the page work offline. Both
  still hold: textures are made by code, and many drones get a light version.
- **The same drone in every screen** (his choice), not only in the hangar.
- **Loose ends get a phase** (22c) between the parts and the library: two are worth
  fixing now; the rest are sorted, so that the list says what is left to do.

Phase 22 (the hangar; the plan and its choices approved by the author, who took
Claude's recommendation on each):
- **PX4's gains are worked out for each drone**: the fastest rate loop with a gain
  margin of 3 and a phase margin of 50 degrees, at the simulator's 100 Hz, slower
  than PX4's own and so the stricter one. I and D follow P in the proportions of
  PX4's airframes; the gyro's filters are those airframes', by propeller. They are
  designed, not flown: the file says so.
- **The battery's voltage does not fall during a flight.** The largest speed is a full
  battery's, already sagging with every motor at full throttle. A lap uses about 1 %
  of the charge, and the ranges draw the largest speed down to 0.9, left until 5 to
  8 % of the charge. What it leaves out is in loose end 95.
- **Only pairs a maker tested together**: a thrust in the hangar is one somebody
  measured. Free combinations would need propeller tables whose source is known.
- **No number where the bench did not go.** A hover under the slowest row says "not
  measured" (the 5 inch): the motor's model is too kind there.
- **What is left over of a frame's weight** (joints, screws, nylon) goes in thirds to
  the arms' ends, the legs and the middle on a frame of tubes; all in the middle on
  flat plates. A guess, held to PX4's X500.
- **How it flies above the rate loop**, chosen with the teacher: attitude gain 6 1/s,
  at most 2.5 rad/s, and a lean of 25 to 37 degrees, less the slower its rate loop
  (`tuning.py` has the numbers). With the Iris's (5, 3.5 and 45) the large ones
  crash on the first course (77, 36 and 44 % finish): they have thrust to spare and
  slow motors, the opposite of the Iris and the X500, so nothing else held their
  tilt back. On the first course and 12 random
  ones, six of them not used to choose, the teacher finishes 99, 100, 94, 93 and 89 %
  on average (5 to 15 inches; the X500 file, 93 %).
- **`drones/x500.yaml` is not touched.** The hangar's X500 is another drone: the bench
  gives its motors half as much thrust again as PX4's model (2.63 against 1.69 times
  the weight, at the same 2.064 kg).
- **The recipe lives in the drone's file**, not beside it: one file to keep. Numbers
  changed by hand in Builder fly as they are; the hangar says which sections they
  are before writing its own over them.
- **A drone without a recipe is not guessed**: the hangar says it was not built there
  and offers the five to start from.
- **The parts that do not fit are dimmed, not hidden**, and choosing one says why.
- Kept out: moving the motors or the arms, parts at an angle, frames of one's own,
  hexarotors, a price list, the current of anything but the motors.

The roadmap after phase 20 (agreed with the author, December 2026):
- **The real drone goes last (24)**: there is none yet. Before it, what lets anyone
  build, try and train: the course editor (21), the hangar (22) and the library
  (23). "A graphical editor only if it earns its place" (phases 15 and 19): now it
  is the aim itself.
- **The hangar starts with X quadrotors**, four or five sizes and a short list of
  parts; hexarotors and odd shapes later.
- **The hangar leans on Setuav/Studio** for its calculations, its catalogue and its
  way of working, after reading its code (phase 22's first step). Its interface is
  not taken: Jineta stays a desktop app whose window is drawn with web technology
  (WebView2, three.js). Moving to PySide6 would rebuild every screen for no function
  missing today; to be thought over if drones are ever trained from camera images,
  which would add a renderer, not another app.

A sober look for the interface (asked for by the author and chosen by him over the
one before, December 2026; the screens to come, the hangar first, follow it):
- **Mantine stays** (his choice): the look is its theme (`theme.js`), a few CSS
  variables (`style.css`) and `desktop.css`. No new dependency, no function added or
  taken away.
- **As a CAD program**: neutral dark greys, square corners, thin lines, small type,
  panels docked to the edges, one line for each number, a narrow rail of screens
  that leaves the room to the scene. Home says what can be done and what is open.
- **Colour only where it means something**: steel blue for what is selected or acts,
  amber for the gates, green and red for how a lap ended.
- **Windows's own typefaces**, so nothing is loaded: Segoe UI, and Bahnschrift (its
  DIN) for titles. Claude's workspace has neither: seen there with others.

Phase 21 (the course editor; choices made by Claude, for the author to confirm
once he has tried it):
- **Inside the app, on its own page**: no new dependency (three.js,
  react-three-fiber and Mantine were there), no second program. It needs the
  window's bridge, so it is not in `python -m tribuna`.
- **The file is still the course.** The editor draws the document Builder has and
  writes its text after every change, so checks, preview, training and the command
  line know nothing of it. A file it has changed keeps its first comments and loses
  the others (YAML's reader drops them); one not changed, or undone back, keeps its
  text byte for byte.
- **Python judges, the page draws.** No rule of the course is written again in
  JavaScript but two for the hand's sake: a gate's margin to the walls (a part
  cannot be dragged where it is refused) and the solids drawn, the latter tested
  against the collision model.
- **All the problems, not the first**, in red on the parts, with the gates and
  obstacles counted from 1 on the page (from 0 in a file).
- **A new gate faces on from the one before it**, to the nearest 15 degrees: a
  course reads as a route, and most need no turning.
- **Fly is the teacher, not a policy**: 16 drones drawn from the drone's ranges,
  the measuring seed, with the stop: seconds, against minutes of training. A course
  the teacher crashes on is a bad one to train on.
- **The questions do not take the desktop's lock**: they change nothing, and the
  window closes at once while a lap is being flown.
- Kept out: scaling parts with the mouse (sliders and numbers do it), several parts
  selected, new shapes (the physics has boxes, columns and two gates), rooms that
  are not a box, flying by hand with a gamepad.

Phase 20 (the drone's thrust as an observation; agreed with the author at its
start, who took Claude's recommendation on every choice, and asked for every step
in one delivery):
- **Each drone is timed for 82.5 % of its thrust** (`RESERVE`). Agreed: start at a
  reserve of 15 %, and up to 20 % without asking if the safety did not come back.
  15 % was enough on the first course, and lost 4 points on 21 courses with the
  X500's teacher; 17.5 % loses 1.1, within the 2 agreed.
- **No drone is slower than before**: the weakest drawn drone's schedule is the
  floor of every drone's.
- **At most a point of safety is given for speed**, against phase 16's policy on
  the same 1024 drones (`examples.thrust_report`).
- **The hover thrust is measured in a flight of its own**, once per battery, not
  in the lap: PX4 does not send its estimate, and it would come late. The same
  number stays all the lap, in training too.
- **The teacher knows the measured number, not the true one**: what its student
  cannot see it must not use.
- **On by default** in `taller train` and the app; `--no-thrust` trains as before,
  to compare.
- **Only one thing changes at a time**: loose end 90 waits; the demo video and the
  policies of before stay.
- **PPO's recipe stays**: a dearer crash looked like a cure with one seed and was
  worse with the next. No recipe is changed on one training of each.
- **384 drones demonstrate, not 96** (step 7), after the X500 lost 10 points on the
  author's six courses: a better copy costs 20 s, the other cure (four times the
  steps of PPO) 11 minutes a course. Seen with two seeds before it was changed.
- **The policy kept is the best of three seeds** (step 8), chosen on the drones of
  seed 12345 and measured again on others (777). The test of `policies/` holds the
  five of before and the two new ones apart: the old ones do not see the thrust.

Phase 19 (Windows app, plan accepted by the author after `b5441a7`).
These are design decisions. Completion is tracked in section 5.

Implementation notes. The author requested one ZIP and a focused test
selection per step, then one full suite before a single push. The script
runs in the author's checkout. A replacement keeps a unique backup and a
failed attempt keeps partial results. The portable build omits the Iris
mesh pending confirmation of redistribution rights. A benchmark counts
visible browser frame intervals while training, with native interaction
checked separately. During validation two symmetric rotors differed by
2.22e-16 in an existing PX4 rejection message. Builder now reports the
first tied rotor within 1e-12, after the unchanged rejection test. This
only stabilises the diagnostic. A completed progress snapshot can precede
the last rename. The desktop waits for child exit before reporting success.

Review of phase 19 (Claude, after `5d86c8b`). The ten steps were read and
run again: 1412 tests on Linux. On the author's PC the built `Jineta.exe`
was looked at (home, Builder's check, the 3D preview, the native menus, the
native Open dialog, licences, the Training and Run screens); no training was
started there. The code did what this section says. Twelve deliberate
mistakes found parts no test watched; they are now tested: the earlier run
put back when the folder swap fails, a folder that is not Jineta's refused
before training, an incomplete replacement not published, "completed"
followed by a bad exit reported as a failure, a negative recent index
refused. Changed:
- **One window per user.** The author had opened two by accident. Both
  write the same recent files, so the last one to save wins. A second
  Jineta now says so and closes (`estribo.runtime.single_instance`: a lock
  on `window.lock` in the settings folder, freed by the system when the
  process ends, even after a crash). `--self-test` needs no lock.
- The dialogs' close button has a name for screen readers, Controls lists
  the C key, and the folder swap is shown as "Saving the run".
- The build writes `LICENSES.txt` with one kind of line end, so building on
  another computer leaves Git clean.

- **A training tried in the app** (the author's PC, the portable build,
  X500, first course): one update with 4 workers in 64 s; the 64 laps
  watched live; the report equal to the saved one; the exported policy the
  same bytes; the same name again numbered `_002`; Stop kept the partial
  results within 2 s; no extra windows. A fault found: a run opened while
  it trained kept showing the state of that moment ("Copying teacher")
  after it ended. The report is now read again on every reply.

Eleven new mistakes on these parts, all caught; 1418 tests in Claude's
workspace. On Windows the lock uses
another system call (`msvcrt.locking`), first run by the author's tests.

1. **A separate desktop package, `estribo/`.** It coordinates `taller`
   and `tribuna` from outside `jineta/`. This keeps the simulator free of
   window code, the viewer free of flight simulation and both existing
   command lines usable on their own.
2. **One English interface.** Keep phase 18's dark theme, icons and
   Mantine shell. Home offers shortcuts and recent files. Builder edits
   and checks files. Preview shows the planned flight. Training controls
   a run. Run plays recordings and shows results. Use the native File,
   Build, Training, View and Help menus for these actions, controls,
   the guide, licences and About. A screen address selects a view of
   the current source, so changing screens need not reopen the file.
3. **Edit YAML in Builder.** Provide templates, line numbers, syntax
   highlighting, saving and errors that identify the file and field.
   Reuse the same checks and preview as the command line. Users can
   change a gate and see it in 3D without another editor or a second
   file format.
4. **Use pywebview's bridge for desktop actions.** The bridge lets the
   local page call specific Python functions. Python chooses and checks
   paths and handles opening, saving, checking, starting and stopping.
   Keep the viewer's HTTP server on loopback and read-only. The ordinary
   browser retains its viewer capabilities. Keep one active source per
   viewer and replace its feed when opening another source.
5. **One active training in its own process.** The window stays usable
   while the training runs its own workers. Confirm closing during a
   training, show errors, stop cleanly and retain partial work. A user
   must be able to tell an interrupted run from a completed one.
6. **Continuous progress with separate clocks** (87). Show checks, path
   planning, the teacher's measurement, imitation, PPO and the final
   measurement. During PPO show updates and steps out of the totals,
   percentage, elapsed time, estimated time left and latest evaluation.
   `run_training` already reports each update. At `b5441a7` the command
   prints only those with an evaluation. Write progress under a dedicated
   subfolder by replacing a complete temporary file, as recordings do.
   A JSON file in the root would make `tribuna.run` read the root as a
   folder of recordings and overlook the stages.

   Reproduced during planning with `test_a_run_from_two_files` on Linux.
   The copy brought 50,976 steps, PPO ran 30,720 and the copy won.
   The viewer placed `3_policy` at 81,696 on the run axis. That measurement
   belongs at 30,720. The chosen agent still has 50,976 steps of its own.
7. **Standard by default in the app and in `taller train`** (85).
   One PPO update covers 96 drones × 320 commands = 30,720 steps.
   Quick keeps 24 updates (737,280 steps), Standard uses 96 (2,949,120),
   Extended 192 (5,898,240) and Custom lets the user choose. Show the
   effective total after rounding up to complete updates. On the author's
   X500 runs on the first course, 90.2 % finished and stopped with the
   old default and 98.8 % in the longer run, against 97.3 % for the
   teacher. These runs used different worker counts. Warn whenever the
   policy finishes and stops fewer drones than its teacher. More steps
   give no guarantee of a better policy.
8. **Measure before settling the automatic worker count** (81). Eight
   was provisional on the author's 8-core, 16-thread machine (four since
   the measurements of December 2026: loose end 81). Repeat
   comparable X500 trainings on the first course with 4, 8 and 16
   workers (24, 12 and 6 drones per worker), keeping steps and settings
   fixed. Compare elapsed time and viewer responsiveness. The number
   of workers must divide 96. Set `OPENBLAS_NUM_THREADS=1` before the
   training starts so linear algebra threads do not compete across workers.
9. **Protect earlier runs** (87). The app defaults to a configurable
   `Documents/Jineta/` with `courses/`, `drones/`, `runs/` and `policies/`.
   Offer Create new run by default (numbered suffix on a name clash),
   Replace existing run or Cancel. The command line still refuses a
   non-empty destination unless explicitly given `--overwrite`. Replace
   only a recognised, inactive Jineta run after validating the inputs.
   Keep the old run until its replacement is ready. Save settings,
   results and duration so a comparison can be read again.
10. **A comparison the user can inspect.** Report how many finish and
    stop, mean lap time, crashes, crashes after the finish, time-outs
    and minimum clearance for teacher and policy. Distinguish the 64
    validation drones used to choose an agent from the 256 measuring
    drones and the 64 of those recorded by default. Offer Watch results,
    Open folder and Export policy. Keep the agent's world with it.
11. **Portable Windows ZIP built with PyInstaller in `onedir` mode.**
    A folder makes startup and worker problems easier to diagnose.
    Track the build recipe (Git currently ignores `*.spec`). Include
    Python, runtime dependencies, compiled page, models, sample files,
    demo policies and licences. Check WebView2 availability. Running
    offline should require no separate Python, Node.js or Git install.
    Before public distribution, verify the Iris model's licence (88).
    If still unclear, use its shape or a model with a clear licence.

Phase 18 (a new interface and real 3D models; agreed with the author at
its start, who took Claude's recommendation on every choice):
- **Public, widely used libraries for the page**, so it does not look
  hand-made: React, react-three-fiber and drei over three.js, Mantine,
  compiled by Vite. **JavaScript, not TypeScript**: one new language at a
  time for the author; the logic is tested.
- **The compiled page lives in the repository** (`tribuna/web_next/`, then
  `tribuna/web/`): Jineta runs, and phase 19's `.exe` is built, without
  Node.js. The price is a generated file in Git; `build.json` and its test
  make sure it is the page its sources make, and fixed file names keep a
  rebuild to the same files.
- **The new page beside the old one** (`--next`) until it does all the old
  one does (step 4): the viewer works at every commit.
- **Labels are sprites in the scene, not DOM over it** (drei's `Html` lost
  its first element; a sprite is drawn with the scene, so it is filmed).
- **Real models where a source is open, the file's shape otherwise**: the
  X500 from the same Gazebo model its physics numbers come from; the Iris
  from PX4-SITL_gazebo-classic despite its repository having no licence
  file (loose end 88).
- **`taller train`'s defaults wait for phase 19**, when the app starts
  trainings (loose ends 81, 85, 87).
- **A model is chosen by the drone's shape** (rotors within 1 mm, the same
  spins), not by a new field in the drone file: a recording keeps the
  shape, so recordings made before phase 18 find their model, and the
  simulator's files do not change for a drawing.
- **The .glb files are in the body axes (FRD from the centre of mass)**,
  not glTF's y-up: the viewer puts them under the drone's body as they
  are, and the tests read rotors and gear straight from them.
- **Plain colours, no textures, ~20-26 thousand triangles per drone**: 64
  drones are drawn at once and the page works offline.
- **A screen per hash inside Mantine's AppShell.** The native menu
  can navigate by changing `location.hash` without fetching a new page.
  Two screens need only the browser's `hashchange` event. Replacing a
  missing or unknown hash keeps Back from returning to the bad address.
  The open course or run determines what can be shown. Choosing another
  file in the same window is work for the app in phase 19.
- **The film uses the same scene without the shell.** Its camera keeps
  the whole image and its clock advances only on the filmmaker's call.

Phase 17 (the final README and the demo; agreed with the author at its
start, who asked for Claude's recommendation on each choice, aiming at the
best final product):
- **Loose end 76 waits for its own phase**: two quick tries (a heavier time
  weight, a teacher timed for the nominal drone) gave no faster lap; the way
  to a faster policy is a new observation (the drone's thrust), which
  changes every agent and `riendas`: not a polish before a demo.
- **One command is the front door** (`taller train`), with the defaults of
  the recipe measured in phase 16; the many examples stay for whoever wants
  every knob.
- **The teacher's recipe lives in one place** (`teacher.learn`): three
  callers had their own copies, and one had drifted (loose end 79).
- **The demo is filmed, not screen-recorded**: the viewer stepped one
  picture at a time and photographed by a browser, so the film is
  reproducible (`python -m examples.demo`), sharp, and its numbers are
  measured as it is made.
- **The demo shows the author's policies**, kept in `policies/`: the
  reference numbers are the author's computer's; they are measured again
  as the film is made (the same numbers here).
- **The README says its limits** (no real drone yet, numbers from a
  simulator model, PPO not faster than its teacher, one policy per course)
  and where every number was measured.
- **A crash after the finish is still a crash** (the referee's and the
  log's columns unchanged); it is counted apart, beside them.

Phase 16 (the automatic teacher; agreed with the author at its start, who
asked for Claude's recommendation on each choice, aiming at the best final
product):
- **The teacher follows the path, not a clock**: its command depends on
  the drone's state alone (where it is on the path, how fast it should go
  there), which is all its student sees (no clock); a drone that falls
  behind is not chased by a reference running away.
- **The schedule is the weakest drone's of the ranges** (all their worst
  ends at once), not a quantile of drawn drones: every drawn drone can fly
  it; PPO makes the policy faster than its teacher.
- **The position loop's gains are PX4's defaults**, an optional key of a
  drone file's gains: the velocity loop's already are, and a teacher with
  the drone's own loops needs no new numbers.
- **One teacher for training** (`--teacher`), the slow path follower kept
  as the classical time to beat.
- **The stop after the finish is part of the phase**: a real flight needs
  it (loose end 71), and a schedule that ends at rest teaches it.
- **The path is clear by construction or refused by name**: the drone a
  sphere of its reach, the training's margin plus half a spacing at every
  sample (so never an overlap between samples, as the course checks);
  repaired by itself (a straighter crossing, a waypoint moved away),
  refused only when that fails.
- **The path leaves the start straight up and ends on a stop run** straight
  on along the last gate's heading, as far as the room allows: the finish
  can be crossed fast and the drone still stop.
- **Chosen by flying, not on paper** (during the phase): a gentler
  straightening of slanted crossings is faster in the schedule and failed
  more drones in flight, so crossings stay along the gate's heading; the
  hitbox turned to the planned attitude was not used (the sphere is robust
  to a drone tilted otherwise than planned).
- **What the teacher's flights showed, kept in it**: the schedule follows
  the reachable speeds (never a step outside the budget); a jerk limit from
  the attitude loop's largest rate; PX4's anti-windup; the drag with the
  rotors' plane; the acceleration fed forward one attitude time constant
  ahead in the schedule's time; the speed of the schedule's first lag time
  at the start; the stop at half the run.
- **No reserve of the budget for the feedback, no larger path margin**:
  neither helped both drones; the copy and PPO deal with what the teacher
  misses.
- **The survey's courses are not the design's**: the teacher was designed
  on the first course and ten random courses (seed 2026); it is measured
  on others (seed 7), the design's beside them.

After phase 15b (the roadmap changed):
- **The automatic teacher comes before the demo** (phase 16; the final
  README and the demo become phase 17): the X500's fast lap (5.8 s) needed
  a teacher timed and tuned by hand for one course; a demo of a program for
  any drone and any course must show it working on pairs nobody tuned.
- **The timing comes from the drone's limits, not from a person**: the
  weakest drawn thrust-to-weight bounds how far the drone may lean, which
  bounds its acceleration along the path.
- **Success is measured on random courses with two drones**, with nothing
  tuned by hand, not on the first course alone.

Phase 15b (the X500 learns from a teacher):
- **A new drone starts from a classical controller that flies it, not from
  another drone's policy**: a policy carries its drone's habits (the
  Iris's lean at the take-off), which millions of steps did not unlearn,
  while the path follower is tuned to a drone in minutes and its copy
  flies from the first evaluation.
- **The teacher is slowed down, not the ranges narrowed**: the ranges are
  the rules a real flight can be held to (`riendas/FIRST_FLIGHTS.md`); a
  drone too weak to race the course at 5 m/s flies it at 3 m/s.
- **The copy keeps the teacher's normaliser while PPO refines it**: PPO's
  rollouts cover a part of the lap at a time, and statistics moved under a
  trained network change what it sees.
- **The starting agent competes for `best.npz`, and the last update is
  judged in every training**: a good start is not lost to a worse
  refinement; the extra evaluation at the end is one of 64 drones.
- **An observation of the drone's thrust (PX4's hover thrust estimate) is
  left for later** (loose end 70): it would let a policy tell a weak drone
  from a strong one and lean as far as each can, the way to be faster than
  the teacher; it changes the observation for every agent.
- **Another assistant's work is taken as a proposal**: read, run, measured
  with this project's own scripts, and rewritten as a step of the plan with
  its tests and this log (December 2026).

Phase 15 (the builder):
- **A drone file is read in `picadero`, not `jinete`**: it carries the
  randomisation ranges, which are the training's (`picadero.randomization`),
  and `jinete` keeps only models; `MultirotorProfile` (a 4-tuple unpacked in
  many places) is kept as it is, inside a `Drone`.
- **Sources are required, section by section**: a YAML comment is lost once
  the file is read, and a drone travels inside every agent trained on it;
  the defaults (gains, PX4, ranges) say where they come from too.
- **THR_MDL_FAC is not a drone file's**: Jineta's rotor turns at its signal
  times its maximum, PX4's motor model inverted exactly; a real drone's
  factor describes its motors, which its thrust coefficient stands for
  (equivalent as long as PX4's factor is right for its motors).
- **The X500's inertia includes its rotors** (10 % above the body's; the
  Iris's profile leaves them out at 1-3 %): the model's rotors are links of
  their own, and the inertia of the whole is what Jineta's one rigid body
  flies. Its body drag is the Iris's generic rule (PX4's EKF2 ballistic
  coefficient), the weakest number again.
- **PX4's allocation is checked as its normalised mix**: PX4 scales
  positions, moment constants and thrusts out of its mix, and its airframe
  files often give a quadrotor X as a +-1 square; what must match is the
  mix (within 0.05, a rotor 2 cm out of place on the Iris), and what does
  not change it is noted, not refused.
- **What the model leaves out is refused, not warned**: a real drone whose
  PX4 runs airmode, battery scaling, gain compression or notch filters
  flies another loop than the one a policy would be trained over.
- **Course checks on the safe side**: frames and ways are sampled 5 cm
  apart and compared with exact signed distances, so a check may refuse a
  course by up to 5 cm but never let an overlap through; the way is a
  straight 0.5 m in front and behind (a choice). Random courses check the
  ways once, on the course drawn: their draws are unchanged.
- **A drone fits a gate level and centred**: a drone that would have to
  cross tilted or off-centre is refused (Jineta's drones do not knife-edge
  through gates); the environment applies it with its margin, so a course
  no lap can finish is refused before a training, not after.
- **An agent keeps its whole world as JSON text**: an agent's info holds
  numbers and text, and the world (course, drone, realism with its ranges
  and PX4, stop, surroundings) is what flies it again; recordings leave it
  out (they keep the course and the drone's shape). The realism kept is
  authoritative (what was flown); the drone's ranges in it are what the
  drone file said. Older agents keep being read by their label.
- **What flies an agent again flies its world**: `policy_course` flies its
  nominal world (it flew the ideal simulator before; `--ideal`), and
  `sensitivity` its own randomised lab (the presets with `--px4-loop`, or
  when it was trained without draws); `realism_for` applies a drone's
  ranges and PX4 only when the drone comes from a file, so the Iris's
  presets (phase 12's ranges included) stay as they were.
- **The stand-in's latency is the total, per command**: each setpoint
  carries the time of its sample, so the network's share is taken off
  command by command, not by an average of the network.
- **A preview is a recording**: one lap of one sample, `standing`, made in
  memory and served as any recording, so the viewer needs only a line of
  text and a colour; the training's charts are hidden for it.
- **No graphical editor**: files, their checks and the preview first (the
  roadmap's "only if it earns its place").

Phase 14b (PX4's rate loop in training):
- **PX4's loop is modelled in Jineta, not PX4 tuned to Jineta's** (loose end
  55): a real drone's rate-loop gains are set by its own vibrations and
  noise, so the simulator must meet PX4 and not the other way round; the
  model keeps PX4's parameter names, so a real drone's values are read from
  its PX4 and set in training. A little of the third option stays: each
  drawn drone's K x [0.8, 1.25] (log), because a real drone's PX4 is tuned
  to it.
- **The model is checked against PX4's own log, stage by stage**: PX4 logs
  its rate loop's inputs and outputs every cycle; replayed through the
  model, each stage is PX4's to float32 rounding. That checks the model
  itself, which the planned run with PX4's gains raised to Jineta's would
  not have (it would only have confirmed the cause). The log's cycles are
  kept as a small fixture (126 kB, `tests/data`), so the tests need neither
  PX4 nor pyulog. In lockstep SITL a setpoint and a cycle can carry the
  same moment; the fixture keeps both setpoints PX4 could have used, and the
  land detector's flag is read strictly before the cycle.
- **What PX4's loop runs on in training**: the environment's 100 Hz step
  (PX4 runs at 250 Hz in SITL, 800 Hz on a flight controller; measured, 100
  Hz instead of 250 Hz moves the response by less than a millisecond, and a
  faster step would cost a slower training); the true rate, or the sensors'
  gyro noise drawn on its own (a real drone has one gyro for both); each
  rotor sent signal x the drone's own maximum speed (the battery is the
  ESC's, not PX4's).
- **The allocation moved from `riendas.thrust` to `jinete.px4`**: the
  environment needs it, and nothing in `jineta` may import `riendas`.
  `riendas.thrust` is gone (its tests are `test_px4_thrust.py`).
- **Phase 14's 41-49 ms were mostly the measuring pipe**: from inside PX4
  (gyro against setpoint) its loop's delay is 21 ms; the rest was ODOMETRY
  (an average of the gyro over the estimator's step, at 100 Hz) and the
  link. The rise (134 ms against Jineta's 64-67 ms) is the loop's.
- **SITL is no reference for a take-off**: SIH's ground stops forces but not
  moments, so a drone on its floor turns as soon as it is asked (phase 11's
  commands replayed: 37 deg of pitch in 0.3 s in SITL, 15 deg on Jineta's
  gear); Jineta's gear is nearer a real drone.
- **Narrowed ranges are rules of the flights** (loose end 46): a range is
  narrowed only where a real drone can be held to it (weighed, a thrust
  stand, a battery swapped above a voltage, a measured chain), so the
  policy's promise becomes a checklist (`FIRST_FLIGHTS.md`); the phase 12
  ranges stay as they were, for comparison and for the old trainings. The
  rotor drag keeps its range although it matters: nothing holds it but a
  measurement.
- **A warm-up over PX4's loop alone**: a policy trained over another loop
  is lost in the randomised lab (it never finished a drawn drone in 8 M
  steps); over PX4's loop alone it relearns the course in ~8 M steps, and
  from there the lab teaches it. `train_realism --warmup` does it.
- **The policy kept is the last one, not the training's best**: the best is
  chosen on the training's 64 drones (+-6 points by chance), and on 1024
  drones never flown the last flies more (31.0 % against 26.5 %).
- **Loose end 45's agent was not diagnosed here**: it never reached Claude's
  workspace; the sensitivity was measured with phase 11's policy, the
  classical baseline and the new policy, and the tool is the author's to
  run on it.

Phase 14 (towards the real drone):
- **PX4's output chain is reproduced, not assumed** (step 1): a normalised
  thrust is a fraction of the rotors' thrust only through PX4's allocation
  (its normalised pseudo-inverse) and its motor model (THR_MDL_FAC); both
  were read in PX4's source and written here with its unit tests' numbers, so
  that the meaning of 0..1 is checked, not guessed (a forum's "multiply by
  the hover thrust over g" is the same thing only when the hover thrust is
  right).
- **The environment and the pilot build the observer with one function**
  (step 2, `course_observer`): the observation itself was already a pure
  function of the state, the next gate and the previous action, but its
  set-up (lookahead, which surfaces in which order, the finish flag) lived
  inside `CourseEnv`; a second copy in the pilot could drift. An agent's
  info does not record its lookahead (2 in every training): a mismatch is
  still caught by the size of the agent's input.
- **The pilot judges the lap from the estimate, and the room exists only in
  Jineta** (step 3): a real drone has no referee; the course's referee runs
  on the samples the autopilot sends, with the drone's hitbox, so a virtual
  wall stops a flight in SITL as a real one would. On a real drone that is
  also a safety net: the flight is stopped when the estimate puts the hitbox
  on a surface, which is where it would be if the estimate is right.
- **What happens at the end of a lap is said, not done, by the pilot** (step
  3): hold, kill or land; what each means for PX4 (Hold mode, motors off,
  Land mode) is the transport's (step 4). Kill for a touch or upside down:
  indoors a drone that has hit something or flipped is safest with its
  rotors stopped; land when the pilot no longer knows where the drone is.
- **pymavlink, not MAVSDK or ROS 2** (step 4): pymavlink is pure Python,
  installs with pip on Windows (a wheel for Python 3.13), and shows every
  message as it is, so what is sent to PX4 can be read and tested field by
  field. MAVSDK hides the messages behind its own server program; ROS 2 on
  Windows is a project of its own.
- **The UDP sockets are made to behave on Windows as on Linux, in riendas**
  (step 4, found on the author's computer): pymavlink 2.4.49 leaves a
  sending UDP connection unbound, and Windows will not receive on it; later
  pymavlink binds it, but riendas binds every connection itself
  (`windows_safe`), so it works with either version; and Windows reports an
  ICMP "port unreachable" as a "connection reset" on the next receive, which
  `receive` skips. Claude's workspace is Linux: the Windows failures
  themselves are only seen on the author's computer.
- **ODOMETRY is the estimate** (step 4): one message with everything the
  pilot needs from one moment of PX4's estimator (EKF2), instead of
  ATTITUDE_QUATERNION and LOCAL_POSITION_NED, which come at different rates
  and moments. Asked at 100 Hz: the policy acts at 50 Hz on the newest
  sample.
- **When PX4 leaves offboard mode, the pilot sends nothing more** (step 4):
  it was PX4's failsafe or the operator taking over, and either is theirs to
  decide; a Hold sent then would override the operator.
- **A stand-in for PX4 made of Jineta before PX4 itself** (step 5): PX4
  needs Linux (WSL2 on Windows) and cannot run in Claude's workspace, so the
  whole chain on our side (messages, the order of the start, timing, the
  end of a lap, the failsafe) is tested against Jineta playing PX4 on a real
  UDP link, step by step, and the author can fly it on Windows without
  installing anything. What it cannot test is PX4 itself: its estimator,
  its rate loop, its checks before arming (step 6).
- **SIH, not Gazebo, for PX4 in the loop** (step 6): SIH is inside PX4 (no
  external simulator, no graphics, lockstep with PX4), so PX4 runs whole
  and light in WSL2 and in Claude's workspace; its quadrotor is simpler than
  Jineta's (linear drag, one arm per axis, one thrust lag, no ground
  effect), and it is set from the profile as closely as its parameters
  allow. What SITL tests is PX4: its estimator, its rate loop and
  allocation, its modes and checks; the physics stays Jineta's question.
- **PX4's frame is put on the course's at the start, only when asked**
  (step 6, `--align`): in SITL PX4's local frame starts where it booted and
  points north; in a motion-capture lab the capture frame is the course's,
  and aligning there would hide a drone put down off its start.
- **The inner loop is the gap that SITL found** (step 7, measured): PX4's
  rate loop with its default gains is slower than the one the policies were
  trained on (rise 135 ms against 83 ms, ~30 ms more delay), and phase 11's
  policy crashes through it. Not decided here, to be decided with the
  author: train with PX4's rate loop modelled in Jineta (its gains,
  allocation and desaturation, from its source), tune PX4's rate gains to
  Jineta's loop (a real drone's gains are tuned for its own motors anyway),
  or randomise the inner loop's speed and delay in training (phase 12 already
  randomises the latency, 0-40 ms).
- **The bridge is a package of its own, `riendas`**, outside `jineta/` like
  `tribuna`: it is not part of the simulator, it carries a trained policy to
  an autopilot, and only it will need pymavlink.

Phase 13 (3D viewer of recorded flights):
- **The viewer is a web page in a window of its own** (step 8, decided by
  the author after using the PyVista window, which looked plain and answered
  the keys and the mouse late): three.js draws it (WebGL: the graphics card
  draws, the browser's engine handles the events), pywebview shows it in a
  desktop window with the system's web engine (WebView2 on Windows; with
  `--browser`, or without pywebview, the web browser). A page cannot read
  the disk, so a small server from Python's standard library answers it, on
  127.0.0.1 only and only reading. Python keeps what it did well (reading the
  folders, the shapes tested on the collision surfaces); the playback moved to
  JavaScript (`playback.js`, no three.js, tested with node) so that a frame
  needs no trip to Python. three.js is copied into the repository (r187, MIT)
  so the page works without internet. The server says each file's kind itself:
  on Windows Python's guess comes from the registry, which can say text/plain
  for .js, and a browser refuses to run a module sent so. The page asks for a
  summary of every recording and only the one being played whole: a long
  training's recordings are tens of MB, a summary ~6 kB. Claude can run the
  page in headless Chrome, so what it shows was looked at before delivery.
- **PyVista drew the first viewer** (decided by the author; replaced in step
  8): a native 3D window
  (VTK) with the mouse to turn the view, a timer for live updates and its own
  2D charts, so no browser or server is needed: the viewer reads the run
  folder itself. Claude's workspace cannot install it, so the window is a thin
  layer (`tribuna/scene.py`) over plain-NumPy parts tested everywhere; every
  PyVista call used was read in PyVista 0.49.2's source (PolyData, copy_from,
  user_matrix, the camera, CornerAnnotation, the timer, key events, sliders,
  Chart2D), and the layer was run in the workspace against a stand-in with
  those signatures. Found that way: the Plotter accepts no new attributes (the
  viewer keeps its state outside it), sliders need a window (none off
  screen), keys and timers are ignored off screen, PyVista's default theme
  writes white text (made black on the white background), and the keys q, v,
  b, C, Up, Down, plus, minus are already PyVista's.
- **A recording is JSON, one file per evaluation** (not a growing file): a
  reader can never meet half a file (written under a temporary name, then
  renamed: a rename in one folder is atomic), any recording can be read on its
  own, and a viewer that is slow or closed changes nothing for the training.
  JSON, rounded for the eye, is ~100 kB for 9 laps of 3 s; a lap ended by the
  time limit (30 s) is ten times that.
- **Recording flies nothing more**: the laps are those the evaluation already
  flies to choose the best agent (the mean action's and 8 noisy ones; 8 of the
  drawn drones; one per validation course), so a training costs the same
  (measured) and the recorded laps are exactly what judged the agents.
- **The agent of every recording is kept** (loose end 43, changed from the
  plan's "an agent every 1 M steps"): one mechanism instead of two, and every
  recording can be flown again exactly. Cost: ~120 kB per evaluation (~5 MB for
  a 30 M-step training at 1 024 drones, ~22 MB at 256).
- **The environment says where a drone touched something** (`info`:
  `crash_time`, `crash_point`, `crash_check`, and each drone's lap clock):
  they are reset with the drone in the same step, so `fly` could not see them
  after it. Arrays of one value per drone, so `CourseSetEnv` and the workers
  join them as before (the gate passes, one per gate, would not join across
  courses: `fly` keeps them from the referee while the lap goes on).
- **Trails are laps, never averages**: the first lap of each earlier recording
  (the mean action's: the policy as it would fly), fading with age; the
  numbers that can be averaged are charted beside them.
- **The viewer draws in NED** with the camera's up at -z: nothing is
  converted, so a point drawn is a point simulated (a drawing with z flipped
  to "up" would be a mirror image: NED with z up is left-handed).
- **The meshes are tested on the collision model's surfaces**: every point of
  a box, column, frame or torus has signed distance zero (1e-12) to the shape
  `campo` uses, so what is drawn is what collides.
- **The viewer's axis is the steps run, stage after stage** (step 6, found in
  a real training): a second stage continues the first stage's best agent,
  which may be older than its last, so in the agents' steps the stages
  overlap and the log's curves would go back and forth. The text of a
  recording still gives its agent's steps.
- **The viewer runs its own loop, not a VTK timer** (after the phase, on the
  author's computer): the window opened and drew its first frame, then nothing
  moved. On Windows PyVista 0.49.2's `show()` does not start VTK's event loop:
  it runs its own (process the events, draw, wait), and a VTK timer created
  before the window exists is bound to no window, so its events never arrive.
  The viewer now opens the window with `show(interactive_update=True)` and runs
  PyVista's Windows loop itself with the step added (`scene.play`: events,
  done?, step by the time that passed, draw, wait the rest of the frame), the
  same on every system; `play` is tested without a window.
- **The drone is drawn at its real size**: on the overview of an 18 m room it
  is small; the key g follows it from 2.5 m behind. Drawing it larger would
  misstate how close it passes to things.

Phase 12 (realism for the real drone):
- **Training is split over processes, not threads**: Python runs one line at a
  time per process (its global interpreter lock), so the parts of the
  environment run in separate processes, each with its own copy of the code,
  and send their arrays through pipes. The learning stays in one process, so
  PPO did not change. Processes are started with "spawn" on every system,
  because that is the only way on Windows and the tests should see what the
  author runs.
- **A training gives the same result with any number of workers**: a drone
  flies the same alone or in any batch, and the parts are joined in a fixed
  order, so the network sees the same batch; a test checks it. Each part has
  its own seed (`worker_seed`), so random courses differ between parts; one
  worker is the bare environment, reset with the seed as before.
- **More workers pay through larger batches**: splitting a fixed number of
  drones makes each batch smaller, and NumPy's cost per call is paid per batch
  (measured in phase 9: the batch engine gains up to ~1 000 drones). With 8
  cores a training can fly more drones at once for the same time per step.
- **The rotor speeds are states, not a filter in the controller's step**
  (step 2): PX4's Gazebo model filters the commanded speed once per physics
  step; here the lag is an equation integrated by RK4 with the rest, so the
  thrust changes inside a step as the rotors speed up. At 100 Hz with tau_up =
  12.5 ms (dt / tau = 0.8) RK4 follows the exponential within 0.3 % of a step
  of the command (measured; exact for its own discrete solution). The state
  grows only with the lag (13 + rotors), so nothing else changed: every module
  reads the body's elements by position and passes the rest on.
- **The controllers do not know the lag** (step 2): the rate loop still asks
  for rotor speeds as if they were reached at once, as PX4's does. With the lag
  a roll-rate step overshoots 10 % instead of 5 % (measured), still stable.
- **The ground effect is Cheeseman and Bennett's, rotor by rotor** (step 3): a
  formula with no fitted number (the rotor's radius, its hub's height, its
  airspeed and its thrust), applied to each rotor at its own hub, so a tilted
  drone is levelled near the floor. Multirotor corrections (the neighbouring
  rotors' and the body's images, Sanchez-Cuevas, Heredia and Ollero 2017) add
  to it, but their coefficients could not be read from an open copy in this
  session; left for when the real drone's thrust is measured near the floor
  (phase 14). For the Iris standing on the floor (hubs 7.7 cm up, z/R = 0.6)
  the factor is 1.21: the take-off is the moment it matters.
- **The ceiling effect is left out** (step 3, changed from the plan): the open
  models found are fitted to small propellers flown millimetres from the
  ceiling (Hsiao and Chirarattananon 2019: 23 and 50 mm propellers), and the
  usual multirotor model (Sanchez-Cuevas et al. 2017) could not be read from an
  open copy. With the training's 5 cm margin the Iris's hubs stay at least
  0.18 m (1.4 R) below the ceiling, where the effect is small, and the courses
  do not fly close to it. Loose end 44.
- **Sensors "B light" with an output predictor** (step 4): the estimator is
  built like PX4's EKF2 around a delayed sensor (a filter at the delayed
  horizon, an output predictor to now with the IMU), so the delay of the motion
  capture costs accuracy, not time; without the predictor the frames would be
  20 ms old (17 cm at 8.6 m/s). It is not EKF2: attitude is not filtered (the
  frames measure it), the biases are not estimated, and the gain is the steady
  state. The real EKF2 comes with PX4 software-in-the-loop (phase 14).
- **One generator for the whole batch's noise** (step 4): a generator per drone
  would keep a drone's numbers independent of its batch, but drawing for 1 024
  drones one by one costs more than the step; the statistics of a drone's
  errors do not depend on the batch, its numbers do. The physics keeps its
  rule (a drone the same alone or in any batch).
- **`atalaya` uses the batch quaternions** (step 4): the estimator works on
  stacks, so `atalaya` imports `escuadron.quaternion` (and `core`); nothing in
  the engine imports `atalaya`.
- **The latency is one delay on the commands** (step 5): from the moment the
  policy sees its observation to the moment its command reaches the rate loop.
  A delay on the observation and one on the command are the same to the
  policy (it acts on information that old); one ring of commands is simpler,
  and the observation stays the estimator's latest. The motion-capture delay is
  separate: the estimator carries it forward (step 4).
- **The randomisation ranges are chosen, not measured** (step 6): they say
  how wrong the profile may be, which only the real drone can tell (phase 14).
  Each range is argued in `picadero/randomization.py`; the widest (drag and
  motor lag, a factor of 2 either way) are on the numbers with the weakest
  sources. The battery is covered by the maximum rotor speed (down to 85 %), as
  decided at the start of the phase.
- **A drone's numbers are arrays only once they differ** (step 6): until
  `set_parameters` is called the batch keeps one value for all, and the
  formulas are the same, so every earlier result is unchanged bit for bit; a
  test gives every drone the profile's numbers one by one and finds the same
  forces bit for bit.
- **The controller flies with the profile's numbers** (step 6): the rate loop
  converts its moments with the profile's inertia and its thrusts with the
  profile's constants, as PX4 flies with its parameters, not the drone's
  truth; the difference is what a policy has to cope with.
- **The sensors are not randomised** (step 6): with motion capture their
  errors are small next to the latency (step 5), which is randomised.
- **The stop after the finish lives in the environment, not in the referee**
  (step 7): the referee still ends the lap at the last gate (its lap time and
  its tests unchanged); the environment flies on the drones that are stopping
  (`BatchFlight.step(..., also)`), asks the monitor about their collisions
  itself, and decides the episode's end. Stopped means hovering (speed, tilt
  and rates small), not landed: touching the floor after the take-off is still
  a crash.
- **The first course becomes harder with the stop** (step 7): its last gate is
  1.5 m from the north wall, so a lap that ends stopped must cross it slower
  than phase 11's policy (7.6 m/s) does. The rule is kept as it is: a real room
  has walls behind its finish line.
- **Drawn drones judge the best agent** (step 8): with randomness in the
  environment one lap says little, so the best agent is chosen on 64 drones
  drawn with a fixed seed (the same 64 at every evaluation, so agents are
  compared on equal terms), and measured at the end on 256 others (another
  seed).
- **A stop must be learned before it pays** (step 8, measured): until a policy
  can stop, crossing the last gate leads to a crash (-5), worse than not
  getting there; continuing the phase 11 policy with the stop it kept crashing
  after the finish for 8 M steps. A dense hint (the overrun, 1 per metre flown
  after the finish) did not change that in 8 M steps. The proposed recipe
  learns the course in the randomised lab first, and the stop after.
- **The first trainings on the author's computer failed, and why** (after step
  8, measured from their logs and agents): no drawn drone finished in either.
  From scratch (loose end 45's first recipe), the first stage learned in 20 M
  steps to pass the first gate and hover until the time limit (30 s). The judge
  never replaced its first agent: with no drone finishing, every agent tied at
  (0, -inf) and only a better one replaces the best, so `best.npz` stayed the
  agent of 0.66 M steps; the second stage, and the stop run after it, started
  from that agent instead of the trained one. Fixed: while none finishes, more
  gates on average break the tie (`_drawn_rank`, tested by breaking it). The
  stop run still got to the third gate, and its last agent (21.4 M steps) flies
  all 64 drawn drones there and hovers until the time limit, also in the ideal
  lab: crossing the last gate, 1.5 m from the wall, has led to crashes, so not
  crossing it pays more. The recipe now continues phase 11's policy (in Claude's
  workspace: 10 % to 22 % of drawn drones in 8 M steps) instead of starting from
  scratch; the stop waits for its result (loose end 45).

Phase 11 (the Iris learns the course):
- **Gymnasium 1.4.0** (the newest, for Python 3.10-3.14) is an optional
  dependency: only `picadero/gymnasium_adapter.py` and its tests need it (they
  are skipped without it). Its checker found that the lap time, nan until a lap
  finishes, made two equal runs look different (nan != nan): the lap time is now
  in the info only once there is one. Gymnasium's source was read and the
  adapter tested against it in Claude's workspace, where it cannot be installed.
- **The network's products use NumPy's matrix product (BLAS)**: a row gives the
  same numbers alone or in a batch to ~1e-14, not bit for bit (measured: BLAS
  adds the terms in another order for other sizes, and for other processors).
  Writing the products out in a fixed order, as the physics does, would make
  training many times slower and the policy no more right. So a policy flown on
  another computer gives actions equal to rounding, and a lap's regression test
  allows for it.
- **PPO's choices are the usual ones** (Stable-Baselines3 and CleanRL): a
  Gaussian with a spread learned apart from the observation, actions clipped by
  the environment (not squashed by tanh), separate networks and optimisers for
  the policy and the critic, advantages normalised per minibatch, gradients
  clipped to 0.5, Adam's epsilon 1e-5, the learning rate falling to zero, no
  clipping of the critic. The normaliser is updated once per rollout (frozen
  while it is collected, so a rollout's observations are all scaled alike).
- **The reward and the training recipe were found by measurement** (Claude's
  workspace, the first course, 256 drones, PPO's defaults, two runs at a time
  on two cores, ~6 000 steps/s each). A: the reward of phase 10 (progress 1,
  gate 1, crash 5): first laps finished at ~5.7 M steps; best mean-action lap
  6.43 s (20 M), but 1.3 cm from a frame and 87.5 % of its noisy laps
  finished. (The prototype before the phase, with a constant learning rate and
  no gradient clipping, had settled on hovering; A did not.) B: a time penalty
  of 1 per second: stuck after the first gate for 7 M steps (stopped). C: 0.25
  per second: its mean action finished a lap from ~2.6 M steps (its noisy laps
  from ~3.8 M), best 4.39 s at 20 M (32 minutes), every noisy
  lap finished, but it passed 0.8 mm from something: it flies on the edge of
  the collision model, where the baseline was required to keep 5 cm. D: 0.25
  per second with the 5 cm margin from the start: crashes were so frequent that
  by 6 M steps every episode ended by the time limit (the drone waited:
  discounted at 0.99, waiting costs at most ~0.5, a crash 5); stopped. E: C's
  best agent trained 10 M more steps with the margin (learning rate 1e-4): the
  policy kept (4.325 s, 15.8 cm; 15 minutes). Two stages (a curriculum) is the
  recipe of `examples.train_course`; run as written it repeats C and E on Claude's
  workspace, and gives a different policy of the same kind on another computer
  (the products round differently and a training amplifies it).
- **The time penalty is small on purpose**: rewarding speed only through the
  discount (A) gives a slower lap; a penalty larger than about the crash
  penalty times (1 - gamma) per step makes an early crash look cheap (B).
- **The safety margin is the baseline's robustness test made a rule of
  training**: the baseline's laps count only if they keep 5 cm from
  everything; the policy's are trained to keep it (the hitbox spheres 5 cm
  larger), and its best agent is chosen among laps that keep it. Judged on the
  course as it is (no margin).
- **How the policy beats the baseline** (its lap, measured): it takes off tilted
  54° forward and reaches 8.3 m/s (the baseline 4.6), banks up to 64° in the
  turns (the baseline's velocity loop limits the tilt to 45°, PX4's
  MPC_TILTMAX_AIR; the policy commands rates, within the same thrust and rate
  limits, and nothing limits its tilt), overshoots gate 3 and comes back
  through it (the referee counts only forward crossings of the opening, so
  this is allowed), and rolls past 90° (137°) to reach the last gate at 1.3 m
  up: the lap ends there, so what comes after does not count (loose end 39).
  The comparison is fair in the commands and in the 5 cm, not in the attitude:
  the baseline keeps PX4's tilt limit.
- **The surroundings are the nearest surfaces' closest points** (step 6): the
  room's faces analytically, each obstacle and frame by p - d grad(d) with the
  gradient of its signed distance by central differences (1e-5 m), the four
  nearest in body axes, nearest first. A fixed number of numbers whatever the
  course (unlike a list of obstacles), and the same kind of information a range
  sensor gives. Rejected: rays cast in fixed directions (a depth image), many
  signed-distance evaluations per ray, left for when sensors come (phase 12).
  Cost (Claude's workspace, 256 drones, random actions): the environment at
  ~0.75 of its speed without them.
- **Random courses are drawn, checked and redrawn** (step 6): every course must
  be flyable along the baseline's path (it keeps 1 m from every obstacle, 0.6 m
  from the walls and the ceiling, and passes no frame but its gate's), so a
  course the policy fails is the policy's failure, and the baseline can be
  measured on every test course (it finished all 20). Validation (choosing the
  best agent, seed 1000) and test (measuring it, seed 2000) courses are never
  trained on.
- **One course per batch, several batches** (`CourseSetEnv`; loose end 30): the
  batch engine flies one course per batch, so k courses are k environments
  stepped in turn. Small batches pay NumPy's fixed cost per call k times: in
  Claude's workspace 2 courses of 128 drones trained at ~5 000 steps/s and 8 of
  32 at ~3 000 (one course of 256: ~12 000). A course per drone in the batch
  engine would remove that cost (loose end 30 stays open).
- **Few courses per update make training swing** (measured, step 6): with 2
  courses at a time the return jumped between -2 and +7 from one update to the
  next (each update learns from the 2 courses in flight); the recipe of
  `examples.train_random` flies 8 courses of 128 drones (1 024 drones, meant for
  the author's computer).
- **A warm start from the first course's policy did not help** (step 6, measured):
  its first layer widened with zero weights for the 12 new inputs (so it starts
  flying as before and learns to use them) crossed 3 validation gates after
  5.2 M steps, against 5 for a policy from scratch at the same point; its spread
  had already shrunk to 0.21 (from scratch: 0.42), and new courses need
  exploration. Not kept.
- **The trained policy is kept in the repository** (`policies/first_course.npz`,
  120 kB: the normaliser, the policy and the critic), so its lap is a
  regression test and `examples.policy_course` draws it without training.
- **The same recipe, two computers, two policies** (after the phase): run as
  written on the author's computer (`python -m examples.train_course`, 72.7
  minutes), the recipe gave a lap of 3.235 s where Claude's workspace had given
  4.325 s. Nothing differs but the rounding of the network's products, which a
  training amplifies (loose end 42): one run is one sample, and 4.3 s was not
  the recipe's limit. The author's policy is the repository's now: faster,
  every noisy lap finished (100 % against 97 %), and it does not flip at the
  finish (it crosses the last gate tilted 18° at 1.19 m, 7.6 m/s, still turning
  at ~3.6 rad/s in roll and pitch; the earlier one crossed it at 144°). Its
  flight: top speed 8.6 m/s, tilt at most 84.6° (more than 60° for 0.95 s), no
  detour at gate 3, every turn cut inside the baseline's path; checked in
  Claude's workspace (the same lap, 3.2346 s, in the batch and the reference
  engines). Its best agent came from the first stage: the second stage's best
  was its first evaluation, after 163 840 steps (weights changed by at most
  0.013), and no later agent beat it. That also showed that an agent's
  `info["steps"]` counted only its own stage; it now counts the steps the agent
  brought with it too (17 694 720 for this policy).
- **PPO is checked against a problem with a known optimum**: the discounted LQR
  of a double integrator, whose gain the Riccati equation gives exactly. With
  episodes cut after 8 steps, the right gain is learned only if truncations are
  completed with the critic's value; treating them as ends gives a gain of about
  a third (measured: [0.64, 0.44] against [1.72, 1.74]).

Phase 10 (training environment and classical baseline):
- **The environment has Gymnasium's shape without depending on it** (decided
  with the author): the library cannot be installed in Claude's workspace (no
  network), so code using it could not be run before handing it over; and the
  vectorised interfaces of Gymnasium (`VectorEnv`) and Stable-Baselines3
  (`VecEnv`) differ, so choosing one now would choose phase 11's library early.
  An adapter of a few dozen lines comes at the start of phase 11 and is checked
  there with Gymnasium's environment checker.
- **The policy acts at 50 Hz** (decided with the author; loose end 8): each action
  is held for two physics steps; the rate loop and the physics stay at 100 Hz.
  About 440 decisions per lap instead of 880 (shorter horizons are easier to
  learn), a usual rate for setpoints from a companion computer to PX4.
- **The environment is batch-native and has no reference twin**: what it adds
  (observation, reward, restarts) is tested by hand and its flight is checked
  against the reference engine (`Multirotor`, `RatePilot`, the course's referee)
  drone by drone, as every batch module is.
- **The landed state of the rate pilot is PX4's**: no integration while landed
  (reset before and after each update), take-off when the commanded thrust
  exceeds the weight, no landing detection (in a lap a touch-down is a crash).
  The motors follow the commands on the ground (the autopilot stops them), so a
  policy can spin up before it lifts off.
- **A vehicle leaves the floor only above 1 cm** (`TAKEOFF_CLEARANCE`, found in
  step 2): at 90 % of the weight on the floor, the gear (sinking 1 mm under the
  full weight) unloads and its feet hop a fraction of a millimetre; the monitor
  took that for a take-off and the feet coming back for a floor crash, so a
  policy hesitating on the floor would have crashed without moving. The
  autopilot never showed it (motors stopped while landed). Every earlier test
  passed unchanged.
- **The action envelope is the autopilot's** (thrust 10-90 % of the maximum,
  rates 3.5 / 3.5 / 1.5 rad/s, PX4's MC_ROLLRATE_MAX 220 deg/s): with the same
  limits, the comparison with the baseline measures the pilot. PX4's acro mode
  defaults to 100 deg/s and its documentation suggests 720 deg/s for experienced
  pilots; widening the envelope is a phase 11 decision (loose end 36).
- **The observation is in body axes**, so it does not depend on where the course
  lies or which way it faces, and describes each gate by four points on the edge
  of its opening (place, size and heading at once; a circle by its inscribed
  square, inside the opening). The attitude is the whole rotation matrix (no
  discontinuity, unlike Euler angles or a quaternion's sign). The previous action
  is included, so a policy can be smooth. Units stay SI: scaling for learning is
  the training's (phase 11). Obstacles are not observed (loose end 33).
- **Progress is measured against the gate targeted at the start of each physics
  step**, also in the step that crosses it: the target changing mid-step would
  pay a jump of minus the distance between gates for crossing one. Summed over a
  lap it pays about the course's length whatever the lap time; speed is rewarded
  through the discount of later rewards, as in Swift. The weights (1 per metre, 1
  per gate, 5 per crash) are a starting point.
- **A crash terminates, the time limit truncates**: after a crash or the finish
  nothing more comes; after the time limit the drone could have flown on, and the
  learning algorithm must not take what would have come as zero.
- **Same-step restarts**: a drone whose episode ends is put back on the floor in
  the same step, its last observation in `info` (as Gymnasium's same-step
  autoreset and Stable-Baselines3's `VecEnv`), so a batch never waits for its
  slowest episode.
- **Observations float32, rewards and physics float64**: float32 is what learning
  libraries use; the observation is converted at the interface only.
- **The baseline is a pure-pursuit path follower over the velocity autopilot**
  (the plan's "through the gate centres with the existing velocity autopilot",
  planned as loose ends 10 and 28 asked): a polyline through entry, centre and
  exit points along each gate's heading; aiming at a point `lookahead` metres
  further on the path corrects drift and cuts corners smoothly; the speed is
  planned from a lateral acceleration in the corners and a braking deceleration.
  It is a reasonable classical reference, not the classical optimum: a minimum-
  time trajectory through the gates, tracked with feedforward, would be faster.
- **The baseline's settings are swept in the batch and must be robust**: the
  fastest lap of a plain sweep (6.48 s) cleared a frame by 6 mm and crashed in 7
  of 33 copies with its settings changed by 2 %: luck, not a time a controller
  can be trusted to fly. A setting counts only if four copies changed by up to
  2 % (seeded) also finish and none comes within 5 cm of anything. The robust
  best (6.773 s) finished 65 of 65 copies at 2 % and 64 of 65 at 5 %.
- **The baseline is also flown through the environment's actions** (its
  velocity and attitude loops at 50 Hz turned into thrust and rates): it
  finishes in 6.76 s, so the action envelope and the 50 Hz rate allow a winning
  lap, and the lap checks the environment's reward over real gate crossings.
- **Loose end 29 is done first** (decided with the author): the overhang formula
  written out gives the same numbers bit for bit and the batch ~45 % more speed,
  which phase 11's training will use.
- **Speed on the author's computer after the phase** (2026-11-11, Windows,
  Python 3.13, one core; `python -m examples.batch_course` and `python -m
  examples.env_random`). Steps per second for all the drones together, times real
  time in brackets; the batch engine flies the gate guidance with the whole
  autopilot, the environment random actions through the rate pilot (each of its
  steps is two physics steps, so 0.02 s of flight):

  | drones | batch engine (phase 9 → 10) | environment (steps/s) |
  |---|---|---|
  | 1 | 241 → 272 (2.7×) | 166 (3.3×) |
  | 16 | 3 665 → 3 778 (38×) | 2 373 (47×) |
  | 64 | 11 813 → 14 290 (143×) | 7 992 (160×) |
  | 256 | 28 048 → 36 548 (366×) | 20 452 (409×) |
  | 1024 | 43 764 → 58 093 (581×) | 32 475 (650×) |

  Loose end 29 gave +33 % at 1 024 drones there (+~45 % in Claude's workspace:
  the collision checks are a larger share of the step on its machine). The
  environment's physics steps (2 × 32 475 = 64 950 drone-steps/s) are a little
  cheaper than the batch engine's, since the rate pilot skips the velocity and
  attitude loops. ~650 times real time is close to Swift's 700. The laps flown
  by `batch_course` are unchanged (8.81 s at 3 m/s; crashes at 3.5 and 4 m/s at
  the same moments).
- **Every step's tests were checked by breaking the code** (32 mistakes over the
  phase); seven survived a first version of the tests and each got its own test:
  the rate pilot's resets before and after the update and its threshold at
  exactly the weight; a crash penalty not masked for ended drones; the pilot not
  set back to landed on a restart; the target gate read after the step (no
  scripted episode crossed a gate; the baseline's lap through the environment
  does); progress allowed to go back. Equivalent mistakes (the same results by
  construction) are noted in each step.

Phase 9 (fast batch engine):
- **Loose end 26 closed by conservative advancement** (step 6). Of the two ways
  in the plan, sampling faster only shrinks the gap (a graze missed is ~ s²/8ρ:
  four times smaller at twice the rate, for twice the cost), while checking the
  move between samples closes it for straight moves at almost no cost. Each sphere
  moves in a straight line from its centre at one sample to its centre at the
  next; a signed distance never changes faster than the point moves, so a sphere
  with gap m can move m without touching, and the move is advanced by the smallest
  m_i / |move_i| over the spheres until a sphere comes within 1 µm (a contact) or
  the next sample is reached. Skipped when the margins at both samples add up to
  more than the longest move (then nothing can touch in between): in the lap of
  the first course the advancement never runs, and the lap costs the same.
- **Contacts with walls, obstacles and gates are timed by the advancement too**,
  not only grazes: when a shape is touched at a sample, the advancement finds where
  a sphere comes within 1 µm and the last bit is linear interpolation of the gap.
  Exact on a flat face approached in a straight line (every earlier exact-moment
  test still passes at 1e-9); on a pillar passed at a slant the old interpolation
  between samples was up to 3.3 ms late at 20 m/s (measured), now within 1.2e-5 s.
  Advancing to the surface exactly (tolerance 0) was tried and rejected: a 45°
  approach then stops a little short (5.5e-7 s early on the existing test), and a
  pass that only brushes a shape never ends. The floor keeps its interpolation:
  for a plane and straight moves it is exact, and nothing can touch it between
  samples.
- **1 µm (`SWEEP_TOLERANCE`) counts as touching**: below that the advancement's
  steps (gap / move) shrink without end on a shape the sphere only brushes. Every
  step advances at least 1 µm / longest move, so it always ends. Physically 1 µm is
  nothing next to the hitbox's own approximation (centimetres).
- **The move is the chord**, not the arc: a sphere off the centre of mass follows
  an arc as the vehicle turns, ~ r (ω dt)²/8 off the chord (0.04 mm for a rotor at
  3.5 rad/s). A test turns a sphere 90° in one step to show it.
- **The step 6 tests were checked by breaking the code** (10 mistakes: never
  sweeping, a prefilter twice too strict, steps twice too long, no last-bit
  interpolation, gaps without the radii, sweeps ignored, a zero move, a tolerance
  of 1 cm, a tolerance of 0). The tolerance of 0 survived the first version (it
  only changes when brushing contacts end); a test of a pass within the tolerance
  was added.
- **The batch monitor checks only the drones it is told to** (`drones`), and the
  batch referee tells it the ones still flying: a drone whose lap has ended is not
  checked, so a finished drone that drifts into a wall stays finished, as in the
  reference, where `run` stops at the end of the lap.
- **The advancement in the batch runs in rounds**: each round asks the shape about
  every sphere of every drone still advancing, and a drone drops out when it
  touches or reaches its next sample; only the drones near a shape take part. The
  rounds end with the slowest drone, so a rare near miss of a few micrometres (a
  few thousand rounds, step 6) holds up its batch for that step.
- **Statuses are codes** (`FLYING` .. `TIMEOUT`, words in `STATUS_NAMES`), a
  collision is arrays (`collided`, `check`, `time`, `position`) and the passes are
  (n, gates) arrays; `collision(i)` and `passes(i)` give one drone's in the
  reference's types, which is how the tests compare them.
- **The step 7 tests were checked by breaking the code** (17 mistakes). Five
  survived the first version of the tests, each a real gap: the floor counted
  before take-off (every drone that started on the floor took off at once), a
  rectangular opening judged by its width only and a circular one 10 cm too wide
  (no move through a gate plane outside its opening), a gate counted although the
  crash came first in the step, and the monitor not reset with the referee (no
  crashed lap was reset). Tests were added for each (drones standing still, random
  moves through both gate types, events in the same step, a crashed drone reset).
- **Cost of the batch referee** (Claude's workspace, the lap of the first course
  replayed, 13 spheres, 3 obstacles, 4 gates): ~1 000 drone-checks/s at N = 1,
  ~28 000 at 64, ~45 000 at 1024, about half the speed of the dynamics with RK4
  (step 3): the collision check is a large share of a batch step.
- **Speed of the batch engine, measured** (step 8, one core; the Iris flying the
  first course with the gate guidance, the whole autopilot, the floor contact and
  the referee with 13 spheres, 3 obstacles and 4 gates; drones that end a lap
  start the next at once; `python -m examples.batch_course`). Drone-steps per
  second, and times real time in brackets; the author's computer measured after
  the phase was closed (2026-11-11, Windows, Python 3.13):

  | drones | Claude's workspace (2026-11-04) | author's computer |
  |---|---|---|
  | reference engine | ~700 (~7×) | 1 031 (10.3×) |
  | 1 | ~200 (~2×) | 241 (2.4×) |
  | 16 | ~2 800 (~28×) | 3 665 (37×) |
  | 64 | ~7 900 (~79×) | 11 813 (118×) |
  | 256 | ~19 000 (~190×) | 28 048 (280×) |
  | 1024 | ~28 000 (~280×) | 43 764 (438×) |
  | 4096 | ~30 000 (~300×) | not measured |

  On the author's computer the batch at 1 024 drones is 42 times the reference
  (43 764 against 1 031), as in Claude's workspace (~40 times). Absolute numbers
  from Claude's workspace are not comparable from one session to the next: on
  2026-11-11, in another session, the same code gave 1 640-1 807 steps/s for the
  reference and 53 839 drone-steps/s at 1 024 drones, about twice the numbers of
  2026-11-04 (its machine changes between sessions). Ratios measured in one session
  (batch against reference, before against after a change) hold; absolute speeds
  are the author's computer's.

  About 40 times the reference from ~1 000 drones on; the gain flattens there, when
  every array operation is large enough that NumPy's fixed cost per call no longer
  matters. Below ~4 drones the batch is slower than the reference (every line is
  an array operation). Swift trained at over 700 times real time; at 1 024 drones
  the author's computer gives ~440 times. Where the time goes at 1024
  drones: the collision checks ~60 % (most of it NumPy's reductions over the last
  axis of small arrays, `np.linalg.norm(..., axis=-1)` and `np.max(..., axis=-1)`
  in the shapes' distances), the dynamics with RK4 ~35 %.
- **Speeds are judged on the author's computer** (after the phase): Claude's
  workspace runs on a different machine from one session to the next (the same
  code was about twice as fast there on 2026-11-11 as on 2026-11-04), so only
  ratios measured within one session of it count: batch against reference, before
  against after a change. Absolute speeds and comparisons with Swift's 700× come
  from `python -m examples.benchmark` and `python -m examples.batch_course` run by
  the author.
- **A further 40 % is measured but not taken** (step 8): writing the distance from
  overhangs (`campo.indoor._distance_from_overhangs`) without reductions, the two
  or three components added by hand, gives the same numbers bit for bit (checked on
  100 000 random points) and takes the batch at 1024 drones from ~28 000 to
  ~39 000 drone-steps/s. It changes the reference's geometry module, which the
  plan did not include: it is the first item of the next speed work (loose end 29).
- **The batch loop advances only the drones still flying**: every drone is
  integrated (the arrays keep their shape), and the ended ones get their old state
  and clock back. `step` returns the laps that ended in that step, so a caller can
  restart exactly those; `reset` starts a drone's next lap (state, clock, referee),
  and its controller's memory is the caller's to reset (`GateGuidance.reset` puts
  the autopilot back to landed).
- **The step 8 tests were checked by breaking the code** (7 mistakes). The
  referee not reset with the lap made two tests loop for ever (the drone never
  starts again): the loops in the tests and in `fly_laps` are bounded now, so such
  a mistake fails instead of hanging. One mistake is equivalent with this guidance:
  a drone reset without `landed` takes off the same way, because the guidance asks
  it to climb from the first step (a landed drone asked to climb resets its loops
  and takes off; a flying one with its loops just reset flies the same climb).
- **The whole cascade goes into the batch engine** (decided with the author). It
  adds no realism (the physics is the same), but it pays twice: the classical
  baseline of phase 10 can be flown on many courses at once (phase 11 compares the
  policy with it on randomised courses), and a whole closed-loop lap is the
  strongest check that the two engines agree.
- **One course per batch**: every drone flies the same room, obstacles and gates;
  their arrays are shaped so that a course per drone can be added in phase 11.
- **Loose end 26 is closed in this phase**, in the reference first (the reference
  is the truth) and then in the batch, so the check is written once against a
  validated model.
- **Before the batch engine, the per-call cost of NumPy was measured**: in Claude's
  workspace `np.cross` on two 3-vectors takes ~27 µs against ~2.7 µs for the
  formula written out, and it was over half of a lap (34 438 calls). NumPy's
  general functions check shapes and move axes before any arithmetic; on a
  3-vector that set-up is the whole cost. `core/vector.cross` writes the formula
  out (the same operations in the same order, so the same rounding): the lap of
  the first course gives the same states bit for bit and runs 1.7 times faster
  (~390 → ~650 steps/s there; 1 031 on the author's computer afterwards). The
  same fixed cost per call is what the batch engine spreads over N drones.
- **The benchmark keeps the fastest of several runs**: the slower ones were slowed
  down by the rest of the computer, not by the simulator.
- **The batch engine agrees with the reference to rounding, not bit for bit**
  (measured in step 2): in the reference, w, x, y, z are NumPy scalars, and a
  scalar's `x**2` goes through C's `pow`, which is sometimes one unit in the last
  place away from `x * x` (on an array `x**2` is `x * x`); `@` hands 3 x 3 products
  to a linear algebra library that may add the terms in another order. Making the
  batch copy those quirks would make it slower and no more right. Inside the batch
  engine bit-for-bit equality does hold: no operation mixes the rows (`matvec`, the
  terms added in a fixed order, instead of `@`), so a drone gives the same numbers
  alone or among any number of others.
- **One vehicle profile per batch**: every drone of a batch has the same mass,
  inertia and constants, like the same course. Parameters per drone come with the
  randomisation of phase 12.
- **Time can be one per drone**: the batch passes `t` to the force model as it
  comes, a float or an (N,) array, because drones reset at different moments
  (step 8) each run on their own lap clock.
- **The batch formulas are written term by term like the reference ones**, so a
  difference between them is a bug, not a choice. The tests of step 2 were checked
  by breaking the code (8 mistakes: a sign in the matrix and in the quaternion
  derivative, the norm squared, R^T instead of R, I instead of I^-1, gravity on
  the wrong axis, the renormalisation in place, the cross product reversed); each
  made a test fail. One lesson from that check: a mistake of the same length as
  the original, restored within the same second, left a stale `__pycache__` that
  Python kept using (it checks the file's time in seconds and its size); delete
  `__pycache__` after breaking code on purpose.
- **Sums over rotors and gear points are loops over them, each line acting on all
  the drones** (four rotors, four feet for the Iris): the terms are added one after
  the other as in the reference, and no operation mixes the drones. A sum along an
  axis of a (N, 4, 3) array would also work, but how NumPy orders such a sum is its
  own business.
- **The batch contact computes every foot of every drone**; a foot that does not
  touch gets exactly zero force (the reference skips it). Adding zero changes
  nothing, so the results are the same, and every drone follows the same
  operations whether it flies or stands.
- **Environment models are the reference ones, called with arrays**: the density
  gets the altitudes (N,), the wind the positions (N, 3), and each may return one
  value for all or one per drone. `sea_level_density`, `no_wind` and
  `ConstantWind` work as they are; the ISA functions do not (loose end 2), and
  indoors they are not needed.
- **The batch multirotor knows its number of drones** (`BatchMultirotor(params,
  n, ...)`), so its commands start as zeros (n, rotors), motors off, as the
  reference starts at zero.
- **The lap replay records the reference commands by wrapping `run`** in the test
  (monkeypatch of `examples.iris_course.run`), so the example does not change for
  the test's sake.
- **The step 3 tests were checked by breaking the code** (11 mistakes: the floor
  pulling, the foot velocity not rotated, the contact moment from the NED force,
  feet counted above the floor, rotor commands not clipped, a rotor left out of the
  mixer, the rotor drag out of plane, airspeed rotated the wrong way, no rotor drag
  moment, the wind's sign, the density ignored); each made a test fail.
- **Controllers in the batch keep one memory per drone** (integrals (n, 3)), and
  `reset(drones)` takes the drones to reset: all, a boolean mask or indices. In
  training each drone starts a new lap when its own ends, so a reset of all of
  them at once is not enough.
- **The batch loops take the reference gains** (`RateGains`, ...): the gains are
  profile data, one set per batch like the rest of the profile.
- **The step 4 tests were checked by breaking the code** (7 mistakes: a column of
  the mixer left out, no thrust clip, a looser anti-windup, the gyroscopic term
  with the wrong sign, a reset of every drone, no integral, the moment without the
  inertia); each made a test fail. A first version of one test drew moments of ~2 N·m,
  far beyond the Iris's yaw authority (at most ~0.85 N·m: two rotors at full
  thrust times the moment constant, 0.06 m), so 496 of 500 wrenches were clipped
  and the free case was hardly tested; with ~0.3 N·m, 320 are clipped, and the test
  now checks that both cases occur.
- **An `if` per drone becomes a mask** (step 5): the reference autopilot returns
  early for a landed vehicle; the batch runs every loop for every drone, then puts
  the integrators of the drones that stay on the ground back to zero and stops
  their motors, which leaves them where the early return leaves the reference.
  Branching formulas (Shepperd's method, the small-angle rotation vector, the
  horizontal thrust limit) compute every branch for every drone and keep the one
  each condition picks with `np.where`; the branches thrown away may divide by zero,
  so they run inside `np.errstate` with those warnings off.
- **The first course is flown in the batch with the reference's gate order**: the
  referee comes to the batch in step 7, so the test records which gate the
  reference referee gave the guidance at every step. The lap is closed loop
  (guidance, cascade, landed start, contact), so it checks the whole autopilot, not
  only the dynamics.
- **The step 5 tests were checked by breaking the code** (18 mistakes). Six
  survived the first version of the tests, and four of them were real gaps: a
  Shepperd branch chosen on half its condition (exact half turns never exercise it,
  and half turns tilted 1e-8 give diagonal terms equal to the last bit; tilted 1e-6
  they differ by ~2e-12 and only the right formula is accurate); the take-off
  threshold (no command asked to climb slower than 0.2 m/s); the reset after the
  loops of the drones that stay landed (only visible in their integrators after the
  call); and the reset before them (only visible in a drone declared landed in the
  air with charged integrators). A test was added for each. Two mutants are
  equivalent, not gaps: below sin(angle/2) = 1e-12 both formulas of the rotation
  vector agree to rounding, and "a flying drone lands" needs no `flying` in the
  mask because the drones on the ground are landed already.
- **First speed of the batch dynamics** (step 3, Claude's workspace; Iris forces,
  floor contact, RK4 and renormalisation, no control or collisions): ~300
  drone-steps/s at N = 1 (slower than the reference: every line is an array
  operation), ~4 600 at 16, ~40 000 at 256, ~98 000 at 4096. The real measure, with
  everything, is step 8.
- **A prototype of the batch dynamics was measured before planning** (Claude's
  workspace, dynamics + RK4 only): per derivative within 5e-15 of the reference;
  the 882 rotor commands of the reference lap replayed in it within 1.2e-13 m;
  ~740 drone-steps/s at N = 1, ~8 500 at 16, ~38 000 at 256 and ~50 000-57 000 at
  4096 (the gain flattens once each array operation is large enough).

Phase 8 (indoor world):
- **The demonstration flight is the simplest guidance**: climb 0.5 m, then fly at
  constant speed straight at the next gate's centre, nose along its heading. It
  finishes the first course at 3 m/s (8.81 s) but crashes into the frame of gate 2
  at 4 m/s (measured): it turns only once a gate is crossed, so at speed it
  overshoots. The classical baseline of phase 10 needs to plan through the gates.
- **The example's function is tested** (`tests/test_course_flight.py` imports
  `examples.iris_course.fly_course`): the whole of phase 8 working together, with a
  regression lap time. ~1 000 steps/s with the referee (13 spheres, 3 obstacles,
  4 gates).
- **Course files are YAML read strictly** (`yaml.safe_load`, then every key checked
  by hand): a typo must not pass silently, and every message names its place.
  `bool` is refused where a number is expected (in Python `True` is an int). The
  constructors' own checks (sizes > 0) are reported at the same place.
- **NED in the files too**, as in the code: one convention everywhere. Its usual
  mistake (a positive z, below the floor) is caught by the layout check, whose
  message reminds that z points down.
- **The layout is checked when a course is read**: a gate's whole frame inside the
  room (its centre at least the frame's reach from every surface: simple and a
  little cautious, independent of the heading), each obstacle's centre (box) or
  base (cylinder) inside the room, the start inside the room and not inside an
  obstacle.
- **The start stands on the floor**: `start_state(rest_height)` with
  `resting_height(gear, mass)`, the height at which the gear carries the weight
  (0.054 m for the Iris: its feet 0.055 m below the centre of mass, sinking 1 mm).
- **The first course** (`courses/first_course.yaml`): an 18 x 10 x 4 m hall with
  four gates (two rectangular 1.6 x 1.4 m, two round 0.8 m radius, two of them
  turned 30° and -40°), a floor-to-ceiling pillar and two crates; time limit 30 s.
- **The referee checks only the next gate, forward**: a gate crossed backwards or
  out of order is neither counted nor a crash, so a drone that misses a gate can
  turn back (a course with gates side by side cannot be cut short). At most one
  gate per step (0.2 m at 20 m/s; gates are metres apart).
- **The earlier of two events in one step wins**, by their interpolated moments:
  crossing the last gate 2 ms before touching a wall is a finish. The lap time is
  the moment of the last crossing, from t = 0 with the drone on the floor (take-off
  included, as in a race from a standing start).
- **The referee calls the monitor itself** and owns the end of the lap (`status`,
  `end_time`, `lap_time`, `passes`); `reset()` resets both. Checked by breaking it
  (6 mistakes); "reset keeps the monitor" passed at first, because the reset test
  flew a lap without a crash: it now repeats a crashed lap.
- **A gate is crossed by the centre of mass**, through the opening and forward: the
  spheres touching the frame are a crash anyway, so "the centre went through the
  opening and nothing touched" is "the drone went through". Backward crossings are
  reported (`forward=False`); the referee decides what they mean. A start exactly
  on the plane counts as after it, so touching the plane without going through
  crosses nothing, and one move is never counted twice.
- **The opening is judged where the plane is cut**, interpolated linearly between
  the two samples (exact for a straight move; the curvature of a 10 ms piece of
  flight moves it by ~a dt²/8, a quarter of a millimetre at 20 m/s²).
- **Frames by their signed distance**, so they are obstacles like any other (the
  monitor's `gates`, reported as kind "gate"). Rectangular: in the gate's plane the
  ring between the outer rectangle and the opening, max(d_outer, -d_opening) (exact
  for a ring of rectangles), extruded to the bar thickness with the box formula;
  tested equal to the union of its four bars (outside a union the distance is the
  smallest). Circular: a torus, hypot(sqrt(u² + v²) - R, n) - t/2.
- **Gates stand upright and turn only about the vertical**, like obstacles; a
  tilted gate is not needed for a first course.
- **The gate tests were checked by breaking the code** (8 mistakes). "The opening
  checked at the end sample" passed at first: every crossing tested went straight
  or ended inside the opening. A diagonal move into the opening and out to the side
  (and the reverse) now tells them apart.
- **The drone collides as a set of spheres fixed to its body** (`Hitbox`): a sphere
  touches a shape when the signed distance of its centre is below its radius, so any
  shape with a signed distance is checked the same way, for one drone or many. The
  monitor takes a list of spheres from the start; step 4 gives the Iris one sphere
  around everything (the plan's "sphere first"), step 4b several.
- **The Iris bounding sphere is 0.3844 m**, the reach of its front rotor discs: hub
  0.2555 m out and 0.023 m up, propeller radius 0.128 m and thickness 0.005 m
  (`rotor_N_collision` of `iris.sdf.jinja`): sqrt((0.2555 + 0.128)² + (0.023 +
  0.0025)²). The exact reach of a disc, not |hub| + radius (the triangle
  inequality, a little more). The corners of its collision box (0.337 m) are
  inside. (Step 4 left the thickness out, 0.3842 m; step 4b added it.)
- **A better shape is a step, not a loose end** (decided with the author, step 4b
  added to the plan): the hitbox sets where the drone fits, so an oversized one
  makes the policy keep away from room it has (slower laps, the MVP's measure) and
  makes the simulated drone unlike the real one (phase 14). It comes before the
  gates (whose frames are checked the same way) and before the batch engine (which
  must reproduce it).
- **The floor is judged by the landing gear, not by the spheres** (changed from the
  plan, which said "after take-off, touching the floor is a crash" without saying
  with what): the drone starts standing on the floor, its centre of mass 5.4 cm up,
  inside its own 0.384 m sphere. A crash is a gear point touching the floor after
  the first sample with every gear point above it. So "touching the floor" means
  "the floor pushes on the drone", and flying 20 cm up is not a crash. Price: a
  drone banked hard or upside down near the floor touches with a rotor first, and
  that is seen late (loose end 25). The walls and ceiling use
  `Room.wall_clearance`, the room without its floor.
- **Collisions are checked at the samples, and the moment interpolated inside the
  step** (linear in the margin between the last free sample and the first touching
  one): exact flying straight at a flat face, error ~g dt²/(8v) in a free fall
  (3e-5 s at 100 Hz). When several checks start touching in the same step the
  earliest one is reported. Rejected for now: checking the segment between samples
  (conservative advancement: a distance never changes faster than the point moves,
  so steps of distance − r along the segment can never jump a contact). With the
  Iris it is not needed (see the tunnelling limit); a small fast profile may need
  it (loose end 26).
- **Tunnelling limit, measured** (straight sampled paths, any phase of the samples):
  a slab of thickness w crossed head on is always seen while the step is shorter
  than 2R + w and can be jumped beyond it: (2R + w)/dt = 79 m/s for the Iris at
  100 Hz with w = 2 cm, four times its top speed. Grazing a rounded edge of an
  inflated shape (radius ρ: R at a box edge, R + radius at a column), the deepest
  contact that can go unseen is ρ − sqrt(ρ² − s²/4) ≈ s²/(8ρ): 1.3 cm at a box edge
  and 1.2 cm at a 5 cm pillar, at 20 m/s.
- **The Iris collides as 13 spheres** (step 4b): one per rotor at its hub, radius
  sqrt(0.128² + 0.0025²) (holds the propeller cylinder exactly), and nine for the
  body. The plan said "one for the body", but the file's collision box (0.47 x 0.47
  x 0.11 m) takes in the arms and the legs: one sphere around it would be 0.337 m,
  0.67 m high, hardly better than one around everything. Cut into cells, each held
  by the sphere through its corners, the box is covered exactly (every point is in
  a cell). 3 x 3 cells (spheres of 0.124 m) chosen: 2 x 2 gives 0.350 m of height,
  3 x 3 0.275 m, 4 x 4 0.256 m (only the bottom improves; the rotors set the top).
- **The 13 spheres are tighter where it matters, not everywhere**: up 0.151 m
  (against 0.384 m), forward 0.280 m, sideways 0.348 m; but a sphere holding a disc
  bulges above and below its plane, so along a front hub the 13 spheres reach
  0.3846 m, 0.2 mm past the bounding sphere. A test first assumed "never farther
  in any direction" and failed on exactly that.
- **Smaller spheres miss deeper grazes** (measured): a graze is missed up to the
  depth of a chord of the sphere that grazes, and a rotor sphere (0.128 m) is a
  third of the bounding sphere: past a 5 cm pillar at 20 m/s up to 3.1 cm (1.2 cm
  before), 7 mm at 10 m/s. Head on, a thin wall needs 58 m/s (the drone's length
  along the path, 0.56 m, + w). Accepted for now; it is loose end 26.
- **Cost of 13 spheres**: ~76 µs per check with two obstacles (57 µs with one
  sphere): every shape takes all the centres in one call.
- **The step 4b tests were checked by breaking the code**: box spheres without the
  height, rotor spheres without the thickness, the disc reach with c_z signed, the
  grid not centred, `extent` not normalised, `contains` asking for all spheres; each
  made tests fail.
- **The monitor stops the run at the first contact**; nothing pushes back from
  walls or obstacles (no contact force), because a collision ends a lap. Cost:
  ~57 µs per check with two obstacles in Claude's workspace, against ~860 µs for a
  step of the Iris with its autopilot (+7 %).
- **The tests were checked by breaking the code**: spheres or feet placed with R^T,
  the floor counted before take-off, airborne from the first sample, no
  interpolation, the first check in the list instead of the earliest, the floor
  height with the wrong sign, the room with its floor, the position not
  interpolated, the ceiling overhang with the wrong sign. The feet with R^T passed
  unnoticed at first (every floor test was level or only yawed, and the gear is
  symmetric): the floor margin is now checked nose up 20° on five headings.
- **The autopilot has a landed state, as PX4 does** (measured first: without it,
  an Iris on the floor with a zero command spun its motors at hover speed and
  floated 3.5 mm up; 3 s pressed down charged the vertical integrator with 3 m/s²
  and the next climb was still 15 % slow 3 s later; after a landing the motors kept
  spinning at 491 rad/s). Landed: motors stopped, every integrator held at zero, so
  waiting on the ground leaves nothing behind (an integrator charged against the
  floor makes a take-off late, or crooked if the rate loop is involved). Take-off:
  a climb command faster than `takeoff_speed` (0.2 m/s).
- **The landing is detected from what a real autopilot knows**, not from the
  contact force: speed below 0.1 m/s while the velocity loop asks for less than 70 %
  of the weight, for 0.5 s. In the air that is impossible for long (at 0.7 g of
  thrust it falls past 0.1 m/s within a few hundredths of a second); only the floor
  holding it up allows it. 50 % was the first choice and took 3.3 s to notice a
  landing (the integrator has to unwind further); 70 % takes 1.3 s. The speed
  condition is what keeps a fast descent (5 m/s asked, thrust below 70 % for most of
  a second while it speeds up) from looking like a landing. A "not asked to climb"
  condition was written first and removed: a climb command always asks for more
  than the weight, so it could never decide anything (a deliberate mistake there
  changed no test).
- **The default is `landed=False`**, a vehicle already in the air: every earlier
  test and example flies exactly as before. A vehicle that starts on the floor is
  built with `landed=True`; one built airborne on the floor finds out by itself
  when asked to descend.
- **Ground contact by the penalty method**: the floor lets a contact point sink and
  pushes back with `N = k·depth + c·(sinking speed)`, never pulling (N ≥ 0).
  Friction `−μN v_t / √(|v_t|² + v_s²)`: Coulomb when sliding, fading to zero below
  the slip speed v_s, because exact Coulomb friction jumps when the velocity changes
  sign and a fixed-step integrator cannot follow it. Force and moment in body axes,
  added by the vehicle to its own (`Multirotor.contact`, any `ForceMomentModel`).
- **The landing gear is vehicle data** (`jinete/contact.py`, not `campo`): contact
  points in body axes, like the rotors. `campo` and `jinete` still only import
  `core`. The floor is the plane z = `floor_z` (0 for the room).
- **The Iris gear from its PX4 file**: the four bottom corners of its collision box
  (0.47 × 0.47 × 0.11 m, centred on the CoM); stiffness so that it sinks the file's
  `min_depth`, 1 mm, at rest (k = 3727 N/m per corner; Gazebo's own contact is
  nearly rigid, kp = 1e12, which a penalty spring cannot be); μ = 1, the SDF default
  (the file's friction block is empty).
- **The damping ratio (0.5) and the slip speed (0.2 m/s) are set by stability at
  100 Hz, not by the source.** A prototype computed every mode of the resting Iris
  (Jacobian eigenvalues) and RK4's amplification `|R(λ dt)|` for each: two modes set
  the limit, the overdamped tilt on the springs (ζ = 0.7 already gives 1.85) and the
  yaw braked by the friction of the four feet (v_s = 0.1 m/s gives 1.34: its rate is
  ~ μ N r² / (v_s I_zz)). A test keeps the gear inside the limit and another shows
  that the neighbouring values are outside it. Price: below 0.2 m/s friction is soft,
  so a foot under a sideways push creeps slowly instead of sticking.
- **The rebound is tested against the exact solution, not the textbook
  restitution** (changed from the plan): e = exp(−ζπ/√(1−ζ²)) assumes a damper that
  also pulls the body back on the way out; this floor never pulls, so the body
  leaves a little earlier and faster (e = 0.617 against 0.605 for ζ = 0.16). While
  touching, the motion is the closed-form damped oscillator around m g / k; it leaves
  where k x + c x' = 0 (found with `brentq`), and then flies freely. At dt = 1e-4 the
  rebound matches to 0.1 % (70.18 mm against 70.11 mm). At 100 Hz the same bounce
  rebounds 68.8 mm (−1.9 %): a hard impact lasts ~5 steps, which is stable but not
  precise; for landing it does not matter.
- **The tests were checked by breaking the code** again: five mistakes (pulling
  floor, friction sign, moment from the NED force, point velocity not rotated,
  damping not shared between the points). Two passed unnoticed at first, both
  because a level vehicle heading North has R = I: the moment is now checked exactly
  with the vehicle banked, and the friction with the vehicle spinning on a heading of
  30°.
- **Shapes are described by their signed distance** (positive outside, negative
  inside, the true Euclidean distance): one number tells both whether a sphere of
  radius r touches the shape (distance < r) and how much room is left, and the
  same function serves collisions, the referee and later the observation of a
  policy. Formulas: box `|max(q, 0)| + min(max qᵢ, 0)` with `q = |p| − half size`
  in the box's axes; vertical cylinder the same with two components (radial,
  vertical).
- **The room is the inside of a box with one floor corner at the origin**:
  `0 ≤ x ≤ length`, `0 ≤ y ≤ width`, `−height ≤ z ≤ 0`, so the floor is z = 0 and
  every position in a room is positive in x and y. Its `clearance` is minus the
  box's signed distance.
- **Obstacles turn only about the vertical** (a yaw, as a heading: positive turns
  North towards East). Tilted obstacles are not needed for a course.
- **Every shape takes one point (3,) or many (n, 3)** and returns a float or an
  array: the batch engine of phase 9 can ask for many drones at once.
- **Tests are checked by breaking the code**: four deliberate mistakes (yaw sign,
  inside part missing, cylinder upside down, room sign) each made tests fail. The
  yaw sign was caught by only one test at first (90° and 45° look the same turned
  either way), so a 30° test was added.

Phase 7 (project goal):
- **The MVP is a quadrotor learning a timed indoor course**, measured against a
  classical baseline on the same course: without a reference, "fastest possible"
  cannot be judged.
- **The policy commands collective thrust and body rates**, the setpoint a real
  PX4 autopilot accepts in offboard mode from a companion computer. In the
  simulator the existing rate loop executes it. Rejected: rotor speeds (no real
  autopilot takes them from outside; the policy would have to learn the mixer) and
  velocity commands (too slow and conservative for a racing course).
- **The reference engine stays the truth.** Speed comes from a separate batch
  engine checked against it, not from simplifying the validated models.
- **Simplest first, one change per phase**: perfect state before sensors, an ideal
  room before randomisation, so each phase's effect can be measured.
- **Real flight is the final goal, not the MVP.** The MVP must be deployable in
  design (interface, rates, limits); the hardware, its profile and indoor
  positioning come in phase 14.
- **The fixed-wing model and the Kalman filter are kept**: both are validated
  engine parts; "any drone profile" includes fixed wings, and indoor flight needs
  state estimation.
- **Git history is kept** (no rewriting): the cleanup is a commit on top.

- Python + NumPy for the engine; performance work only when profiling shows a need.
- RK4 fixed-step as the default integrator.
- NED frame from day one, to avoid a later refactor.
- Simulation decoupled from visualisation.
- Gravity is constant (9.80665 m/s²): its change with altitude is ~0.3 % at 10 km,
  far below the uncertainty in vehicle aero parameters.
- Air density varies with altitude (~10 %/km) and matters. Dynamics receive a
  density model `altitude -> rho` from outside; the full ISA model lives in `campo`
  (phase 5). Until then, constant sea-level density is the default.
- Aerodynamics are NOT computed from 3D geometry at runtime (that would be CFD).
  3D models are visual only. Each vehicle carries precomputed coefficient models
  (CD, CL, CY, Cl, Cm, Cn as functions of alpha, beta, Mach, control deflections),
  from published data, DATCOM, XFLR5/AVL or offline CFD. Runtime: airspeed in body
  axes (via quaternion) → alpha, beta → interpolate → forces/moments. Multirotors
  use per-axis body drag + linear rotor drag.
- Rigid-body state mixes frames on purpose: position and velocity in NED, angular
  rate in body axes. With NED velocity the translational equation has no Coriolis
  term (−ω × v_b), and each equation is written in the frame where it is natural.
  Airspeed in body axes (for alpha, beta) is obtained later as `Rᵀ(v − wind)`
  (phase 6).
- `RigidBody` takes a `force_moment(t, state) -> (F_body, M_body)` callback. Gravity
  is NOT part of it: the body adds it in NED. Any coupling between attitude and
  translation (thrust direction, aerodynamics) lives in that callback, never in
  `derivative()`. The callback receives the full state, so forces can depend on
  attitude and angular rate.
- RK4 does not preserve the quaternion norm. `simulation.run` has an optional
  `post_step(y) -> y` hook applied after every step; `rigid_body.normalize_attitude`
  renormalises the quaternion. Without it the norm drifts (~3e-3 after 100 s at
  dt = 0.1 and ω ≈ 5 rad/s; ~3e-8 at dt = 0.01).
- Decoupling is tested in vacuum only (zero force model): rotation alone does not
  change the centre-of-mass motion. In air it does (attitude changes alpha/beta and
  hence drag and lift); that effect belongs to the aerodynamic force model and gets
  its own test in phase 6.
- `RotatingBody` (attitude only) is kept next to `RigidBody` for now although both
  use the same Euler equations. Revisit in phase 6 (possible shared function).
- **ISA scope:** two layers, troposphere (0–11 km, −6.5 K/km) and isothermal layer
  (11–20 km). Altitude is treated as geopotential without conversion (difference
  ~0.17 % at 11 km). Above 20 km results are not valid and this is documented, not
  enforced: drones fly far below. Below sea level the
  troposphere formulas simply continue.
- ISA keeps its own `STANDARD_GRAVITY` (same value as `GRAVITY`) on purpose: g0 is
  part of the ISA definition, not the gravity model of the simulator.
- Speed of sound is available (`isa_speed_of_sound`) so Mach can drive aero
  coefficient tables in phase 6.
- **Wind only acts through airspeed:** drag uses `v − wind`, the state keeps the
  ground velocity. A body released in wind drifts towards the wind velocity with a
  lag of the order of `v_terminal / g` (~1.8 s for the example body).
- `ProfileWind` interpolates NED components, not speed and direction, so a wind
  turning through north does not swing through south.
- `PowerLawWind` clamps the height to `[0, gradient_height]`: zero wind at and below
  the ground, constant above the gradient height. Exponent 0 gives a uniform wind
  (`0**0 = 1` in Python, covered by a test).
- `DiscreteGust` is the deterministic "1-cosine" gust, uniform in space (no gust
  front travelling across the field). `CombinedWind` sums any models.
- **Stochastic turbulence (Dryden/von Kármán) is deferred:** it needs a seeded
  random generator to keep runs reproducible for Monte Carlo, and it only matters
  once vehicles have control loops (phase 6+).
- **Vehicle parameters come from open sources:** published research platforms and
  airframes (e.g. open quadrotor datasets, PX4 SITL models, XFLR5/AVL analyses).
  A profile that stands for a class of vehicle rather than a specific one (e.g.
  "small fixed-wing drone") says so in its comment.
- Shared interfaces (`GRAVITY`, `DensityModel`, `WindModel`, `sea_level_density`,
  `no_wind`) moved from `point_mass.py` to `core/environment.py`, so `RigidBody`
  and `campo` no longer depend on the point-mass model. `point_mass` still imports
  them, so old imports keep working, but new code imports from `environment`.
- Physical validity is checked once, at construction: mass > 0, drag area ≥ 0,
  inertia symmetric + positive definite + triangle inequality (flat-plate equality
  allowed). The validated inertia is read-only because its inverse is cached; a
  silent in-place change would leave a stale inverse.

Phase 6a (quadrotor):
- **Phase 6 is split**: 6a quadrotor + control, 6b fixed wing.
- **Discrete controllers with zero-order hold.** A PID has memory (its integral).
  `force_moment` is called 4 times per RK4 step at trial states, so a controller
  inside it would update its memory 4 times with states that are not real. Instead
  `run` calls `pre_step(t, y)` once per step; the controller sets the vehicle
  commands there and they stay constant for the whole step, as in a real autopilot.
  The rigid body stays pure and the state stays 13 elements (rejected alternative:
  appending the controller states to the state vector). For now the control rate is
  the simulation rate (1/dt); a wrapper can run a controller every N steps if needed.
- **Profiles separate from code** (see conventions). The first profile is the 3DR
  Iris of PX4 SITL (`iris.sdf.jinja`): open and well documented, used to validate
  the model. Its thrust-to-weight ratio is only 1.896 (max 7.07 N per rotor; hover
  at 3.73 N per rotor = 799 rad/s, 73 % of the 1100 rad/s maximum): enough to
  validate the models and fly a first course, low for racing (racing quadrotors are
  around 5–10). A more agile profile will be added later as data, with its own
  sources.
- Iris mass = base_link 1.5 kg + 4 × 0.005 kg rotors = 1.52 kg. Inertia = base_link
  only: the rotors would add 1–3 % (parallel-axis terms), below the uncertainty of
  the published values.
- **Mixer** built from the rotor positions and spins, not a hand-written X matrix
  (the Iris is not square: arms 0.13/0.22 m front, 0.13/0.20 m back). Allocation
  matrix rows: total thrust, roll `−y_i`, pitch `x_i`, yaw `spin_i · moment_constant`.
  Inverse with the pseudo-inverse (exact for 4 rotors, minimum effort for 6 or 8).
  Layouts with rank < 4 are rejected (e.g. all rotors spinning the same way cannot
  yaw). Rotor thrusts are clipped to `[0, T_max]`; when that happens the produced
  wrench differs from the requested one.
- **The vehicle input is the rotor speed** [rad/s], like an ESC command, clipped to
  `[0, Ω_max]`. Motors respond instantly: the Iris motor time constants (12.5 ms up,
  25 ms down) are not modelled.
- **Thrust, reaction torque and rotor drag scale with ρ/ρ_ref** (ρ_ref = 1.225 kg/m³):
  propeller theory gives `T = C_T ρ n² D⁴`, and the PX4 constants are sea-level
  values. At 3000 m the Iris has ~74 % of its sea-level thrust. With that factor
  the rotor drag grows like √ρ at constant thrust, the same law the PX4 EKF2 drag
  model uses.
- **Rotor drag** (Gazebo motor model form): at each hub,
  `−(ρ/ρ_ref) · c_rd · Ω_i · v_perp,i`, linear in airspeed, with v_perp the hub
  airspeed in the rotor plane including `ω × r_i`. Applied at the hub, so it pitches
  the nose up in forward flight (hubs 0.023 m above the CoM) and damps yaw rotation.
  `c_rd = 0.000175` from `iris.sdf`.
- **Body drag** (PX4 EKF2 drag model form): `−½ ρ CdA_i u_i |u|` per body axis
  (isotropic when the CdA are equal). The Gazebo Iris has no body drag; CdA =
  m / 100 kg/m² = 0.0152 m² from the default PX4 ballistic coefficient
  (`EKF2_BCOEF_X/Y`), a generic value not measured on the Iris. No open value for
  the vertical axis: same CdA as a placeholder.
- **Not modelled, on purpose:** the Gazebo thrust loss with axial airspeed
  (`1 − v/25`, it reduces thrust equally when climbing and descending, which is not
  physical), the Gazebo rolling moment (coefficient 1e-6, negligible) and the
  gyroscopic moments of the rotors.
- The in-air decoupling test pending since phase 4 is done: with the same ground
  velocity, a level quad feels rotor drag and a nose-up one (air along the rotor
  axis) does not.

Phase 6a (control):
- **Cascade** velocity → attitude → body rate → mixer → rotor speeds, each loop a
  discrete controller called from `pre_step`, each one slower than the loop it
  commands.
- **Rate loop: PI, no D.** It asks for an angular acceleration
  `α = kp·e + ki·∫e` and turns it into a moment `M = I·α + ω × Iω`; the second term
  cancels the gyroscopic coupling, so each axis is exactly `ω̇ = α`. With
  instantaneous motors the plant is first order and needs no D (PX4 uses one; it
  matters with motor lag and sensor noise). Anti-windup: the integral term is
  clamped. kp chosen here (PX4's are in its normalised mixer units and do not
  transfer): roll/pitch 20 1/s (τ = 50 ms), yaw 5 1/s (little yaw authority).
- **Rate-loop integral from the PX4 I/P ratios** (0.2/0.15 roll and pitch, 0.1/0.2
  yaw), which are unit-free and do transfer. The first choice, critical damping of
  the rate loop alone (`ki = kp²/4`), left a slow tail in the attitude response
  once cascaded: tuning a loop alone is not tuning it in the cascade.
- **Attitude error** `q_err = conj(q_cmd) ⊗ q`: the rotation from the commanded to
  the actual attitude, in body axes. Turned into a rotation vector the short way
  (flip q if w < 0: q and −q are the same attitude), and `ω_cmd = −kp·θ`, clipped to
  the rate limits. `kp_att = kp_rate / 4` makes the cascade critically damped when
  the rate loop is P only (natural frequency kp_rate/2). Values 5, 5, 1.25 1/s,
  same order as PX4 (`MC_ROLL_P` = 4.0, `MC_YAW_P` = 2.8, same units). Rate limits
  3.5 rad/s roll/pitch (PX4 220 deg/s), 1.5 rad/s yaw.
- **Velocity loop** with the PX4 default gains, which are in the same units
  (acceleration per velocity error): kp 1.8 / 1.8 / 4.0, ki 0.4 / 0.4 / 2.0, tilt
  limit 45 deg; PX4's D term is left out. Thrust vector `F = m(a − g)`; limits with
  the vertical part first (thrust range 10–90 % of the maximum, the rest of the
  horizontal part up to the tilt limit); attitude with body z against F and the
  nose towards the commanded heading (`quaternion.from_matrix`, Shepperd's method);
  total thrust = F projected on the *current* thrust axis (Lee/Mellinger), so a
  vehicle still turning does not push the wrong way and gives no thrust upside
  down.
- **Velocity integral limit 5 m/s²** (chosen): with 3 m/s² the integral saturated in
  a 10 m/s cruise (drag needs ~3.6 m/s²) and the speed stuck at 9.7 m/s. It also
  covers the ~3.4 m/s² lost at 3000 m.
- **The controllers do not know the air density.** They convert thrust to rotor
  speed at the reference density; the vertical integral absorbs the difference
  (tested at 3000 m).
- **Closed-loop tests compare with the exact discrete solution** where possible
  (P-only rate loop: `e_(k+1) = (1 − kp·dt) e_k`; P-only rate + attitude: a
  two-line recursion), not with the continuous one: with a zero-order hold the
  discrete solution is what the simulation must reproduce (to 1e-9 / 1e-6), and
  the continuous one differs by about 1 %.
- **Top speed of the model: 20.7 m/s (74 km/h)** at the 45 deg tilt limit (example).
  No published top speed of the Iris was found, so it is plausible but not
  validated. The PX4 SITL Iris weighs 1.52 kg; the real Iris+ is listed at
  1.282 kg (iFixit): the model is the SITL vehicle, not the retail one.

Phase 6b (fixed wing):
- **Air data** (`aero.air_data`): V, α = atan2(w, u) (keeps the quadrant: tail first
  is 180°), β = asin(v/V) in [−90°, 90°]; α > 0 air from below the nose, β > 0 air
  from the right. Below `min_speed` the angles are 0, never NaN. The inverse
  `airspeed_from_air_data` builds [u, v, w] from V, α, β (for trim).
- **Aerodynamic model** (`jinete/fixed_wing.py`) as in Beard & McLain, *Small
  Unmanned Aircraft*, ch. 4: coefficients = sums of stability and control
  derivatives; rates made nondimensional (p b/2V, q c/2V, r b/2V) so one derivative
  holds at any speed; lift and drag rotated into body axes by α (stability axes),
  side force and moments with β directly (good for small β, as the source). Static
  lift: the linear curve blended into a flat plate (2 sin²α cos α) past the stall by
  a sigmoid σ(α; M, α₀). Drag: parabolic polar C_D_p + C_L_lin²/(π e AR).
- **Generic small fixed-wing profile** (`SMALL_FIXED_WING`): Aerosonde-class numbers
  from the open-source simulator of the same book (`mavsim_public`,
  `aerosonde_parameters.py`): 11 kg, b = 2.90 m, S = 0.55 m², AR = 15.2. The source
  file is a student template with the force equations left blank, so only its
  parameters are used; its linear drag model (C_D_0, C_D_alpha) is not.
- **Control signs as in the source:** elevator > 0 trailing edge down, pitches the
  nose down; aileron > 0 rolls right; rudder > 0 yaws the nose left.
- c_ell is the rolling-moment coefficient (C_l in most books), renamed so it cannot
  be read as lift.
- **Propulsion: the source's motor + propeller model**, chosen over a simple throttle
  → thrust law (the source no longer lists the constants of the simple law, and that
  law gives ~790 N of static thrust, 7 times the weight). The throttle sets the motor
  voltage; the rotor speed is where motor torque K(i − i0) equals propeller torque
  ρn²D⁵C_Q(J): a quadratic in Ω. Thrust ρn²D⁴C_T(J). Written multiplied out (no
  division by n), so it also holds for a stopped propeller. Density enters through the
  physics, with no extra factor. Static thrust at full throttle ~82 N (thrust-to-weight
  0.76). Checked against the reference values of the source's chapter 4 check script
  (T = −12.4307 N at 25 m/s and throttle 0.5) to 1e-12.
- **The motor is stiff** (K²/R large): Ω ≈ throttle · V_max / K almost whatever the
  load. The throttle sets the rotor speed; the airspeed decides what the propeller
  does with it (+30 N at rest, −5 N at 25 m/s, both at throttle 0.6).
- **Throttle 0 is not "engine off"**: with no voltage the motor is a shorted
  generator and the windmilling propeller brakes (−21.9 N at 25 m/s, twice the
  airframe's drag). A glider is `FixedWing(params)` with no propulsion.
- **The propeller sees the axial airspeed u**, not V (the advance ratio is defined
  with the axial inflow; the source uses V). Reverse flow (u < 0) is taken as 0: the
  fits have no data there. Ω is clipped at 0 (below the no-load voltage the motor
  cannot turn the propeller; the root would spin it backwards).
- **Thrust along body x through the CoM; the propeller torque rolls the airframe
  with −Q** (sign confirmed by the source's case 1). Not modelled: P-factor,
  slipstream on the tail, gyroscopic moment of the propeller, motor lag.
- **Vehicle checked against the source** (`chap4_check.py`): case 1 (level, 25 m/s)
  exact to 1e-9 in forces, moments and angular accelerations; case 3 (any attitude,
  rotating, gust) to 1e-6 once the u-versus-V difference of the propeller is undone,
  except F_y, 0.0015 N off (3e-5), not explained (loose end 18). The source's case 2
  is not used: its script computes it with the airspeed of case 1.
- **Glide test**: for a fixed elevator, C_m = 0 gives α, tan γ = −C_D/C_L and
  L = W cos γ give γ and V (elevator −0.1: α 2.35°, L/D 9.6, γ −5.94°, V 26.68 m/s).
  The analytic state is an equilibrium to 1e-12, and a glider released level and
  20 % slow settles on it after the phugoid dies out.
- **Trim as a 6×6 root problem**: three forces and three moments zero; unknowns α, β,
  elevator, aileron, rudder, throttle; φ = 0 fixed (wings level; seven unknowns for
  six equations). `scipy.optimize.root` (Powell hybrid). Lateral trim is not zero: the
  aileron holds the propeller torque (+0.36° at 25 m/s, β 0.02°).
- **The trim starts from a textbook estimate** (lift = weight and C_m = 0, linear in α
  and elevator; then the throttle with thrust = drag). From a fixed guess the solver
  jumped past full throttle, where the clipped thrust has no slope, and failed at some
  speeds that do trim (32.05 m/s); with the estimate it trims at every speed from
  12 to 32.45 m/s at 100 m. Top level speed ~32.5 m/s.
- **Linearisation by central differences** of the full 13-state derivative at the
  trim; eigenvalues give the modes; the zero ones (position, heading, quaternion
  norm) are left out; a mode is lateral or longitudinal by its eigenvector. At
  25 m/s: short period ωn 10.80 rad/s ζ 0.438; phugoid ωn 0.500 rad/s (13.1 s)
  ζ 0.276; roll −21.7 1/s; Dutch roll ωn 4.71 ζ 0.236; spiral +0.090 1/s.
- **Lanchester overestimates the phugoid frequency by ~10 %**: it holds α constant.
  Letting the short period settle quasi-statically, ωn = √2 g/V · √(−M_α/ω_sp²),
  matches to < 1 %. **The phugoid is damped mostly by the propeller**: its thrust
  falls with speed, so ζ is 3–4 times the constant-thrust value.
- **The profile is spirally unstable** (C_lβ C_nr < C_lr C_nβ: −0.0059): a bank of
  0.5° grows to ~7° in 30 s (doubling ~7.7 s at 25 m/s). Common in small UAVs; the
  autopilot holds the roll.
- **Autopilot by successive loop closure** (Beard & McLain ch. 6): course → roll →
  aileron; altitude → pitch → elevator; airspeed → throttle; sideslip → rudder (PI to
  β = 0). Gains from second-order models of each axis at the trim.
- **Roll and pitch gains from the surface authority** (the source's rule: kp = surface
  limit / error that saturates it), not from a chosen natural frequency. With a
  chosen ω the pitch gain at 30 m/s came out almost zero (the static stability alone
  already gave ~11.8 rad/s), the aircraft barely followed the pitch command and a
  descending reversal ended 117 m lower (regression test). A slow inner pitch loop
  (6 rad/s, below the short period) was unstable: Beard's pitch model ignores the α
  dynamics.
- **Trim feedforward** in the autopilot: the elevator, throttle and pitch of the trim
  are added to the loop outputs. Without it the slow altitude integrator had to
  build the trim elevator alone and the pitch oscillated for tens of seconds.
- **Design choices** (`SMALL_FIXED_WING_AUTOPILOT`): surfaces ±30° (only the
  autopilot clips, loose end 17); bank ≤ 35° (at 18 m/s and 45° the elevator
  saturated and a 90° turn lost 12 m); pitch ≤ 20°; course loop 8 and altitude loop
  15 times slower than their inner loops (12 left a slow oscillation after a 20 m
  step); airspeed 0.8 rad/s; sideslip 2 rad/s; anti-windup by conditional
  integration. 100 Hz: at 50 Hz the roll loop (11–19 rad/s) degrades.
- **Orbit guidance**: the vector field of Beard & McLain ch. 10,
  χ = φ + λ(π/2 + atan(k(d − R)/R)), gain 2. The autopilot holds a 150 m orbit at
  18 m/s within 0.5 m, at the bank of a steady turn, atan(V²/gR).

Phase 6c (Kalman filter):
- **The Kalman filter is a set of plain functions** (`atalaya/kalman.py`): `predict`
  and `update` take matrices and return new arrays, and know nothing about vehicles
  or sensors; whoever uses them holds the state and the time.
- **Covariance update in Joseph form**, `(I − KH) P (I − KH)ᵀ + K R Kᵀ`: the same as
  `(I − KH) P` with the optimal gain, but always symmetric and positive
  semi-definite, also with rounding errors. The gain is solved with
  `np.linalg.solve`, not by inverting S.
- **Continuous white-noise acceleration** (`white_noise_acceleration`, spectral
  density q [m²/s³]): predicting an interval in one go or in pieces gives exactly
  the same covariance, so a filter predicted at the simulation step between
  measurements does not depend on the step. The piecewise model (one random
  acceleration per interval) does depend on it; it is kept because the alpha-beta
  filter has its closed-form steady state (Kalata) with it, which tests the filter.
- **Consistency is tested with NEES**, `eᵀ P⁻¹ e`: over N seeded runs its average is
  a χ² with 6N degrees of freedom divided by N when the filter's model matches the
  truth (5.67–6.05 against the 99 % interval 5.50–6.53 over 300 runs); an
  overconfident filter gives 49–304.

## 7. Current state

- `jineta/core/integrators.py` — `euler_step`, `rk4_step`, `Derivative` type alias.
  Tested against free fall. `rk4_step` works on any array shape (an (n, 13) batch).
- `jineta/core/vector.py` — `cross(a, b)` (3-vectors or stacks, bit for bit equal
  to `np.cross`, ~10 times faster on one pair) and `matvec(matrix, vector)` (3 x 3
  products on stacks, the terms added in a fixed order).
- `jineta/core/environment.py` — interfaces between dynamics and environment:
  `GRAVITY`, `DensityModel`, `WindModel`, and the defaults `sea_level_density` and
  `no_wind`.
- `jineta/core/strict.py` — strict reading of the files users write (phase
  15): `FileError`, `keys`, `shape`, `text`, `number` (the `1.0e-3` hint),
  `positive`, `non_negative`, `integer`, `vector`, `items`, `build`.
- `jineta/core/inertia.py` — `inertia_tensor(value)`: validates a 3x3 inertia tensor
  and returns a read-only copy.
- `jineta/core/point_mass.py` — `PointMass` dataclass (mass, drag_area, density
  model, wind model; validated) with `derivative()`: constant gravity + quadratic
  drag on the airspeed, `D = -½·rho·CdA·|v − w|·(v − w)`.
- `jineta/core/simulation.py` — `run(f, y0, dt, t_end, stop=None, post_step=None,
  pre_step=None)`: fixed-step RK4 loop. Per step: `pre_step(t, y)` (called with a
  copy of the state at the start of the step; controllers act by side effect and
  their commands are held for the step), RK4, `post_step(y) -> y`, `stop(t, y)`.
  Returns `(times, states)`. The docstring documents every argument.
- `jineta/core/quaternion.py` — `multiply`, `from_axis_angle` (accepts any
  array-like axis), `conjugate`, `to_rotation_vector` (short way, angle in
  [0, π]), `normalize`, `to_matrix`, `from_matrix` (w ≥ 0, Shepperd's method),
  `from_euler(roll, pitch, yaw)` and `to_euler(q)` (ZYX, display and controllers
  only), `derivative(q, omega_body) = ½ q ⊗ [0, ω]`.
- `jineta/core/rotating_body.py` — `RotatingBody` dataclass (validated inertia 3x3,
  torque model) with Euler's equations `ω̇ = I⁻¹(M − ω × Iω)`; inverse inertia
  computed once in `__post_init__`. Also `TorqueModel`, `zero_torque`.
- `jineta/core/rigid_body.py` — `RigidBody` dataclass (validated mass and inertia
  3x3, `force_moment` model) with the 13-element `derivative()`: body force rotated
  to NED with `R(q)` + gravity, plus quaternion kinematics and Euler's equations.
  Also `ForceMomentModel`, `zero_force_moment`, `normalize_attitude` (post-step
  hook).
- `jineta/campo/atmosphere.py` — ISA 0–20 km: `isa_temperature`, `isa_pressure`,
  `isa_density`, `isa_speed_of_sound` (scalar functions of altitude), plus the ISA
  constants (`SEA_LEVEL_*`, `GAS_CONSTANT_AIR`, `LAPSE_RATE`, `TROPOPAUSE_*`, ...).
  `isa_density` plugs directly into `PointMass(density=...)`.
- `jineta/campo/wind.py` — `meteorological_wind` (FROM-direction → NED vector),
  `ConstantWind`, `ProfileWind` (table vs altitude, linear interpolation, end values
  held outside), `PowerLawWind` (boundary layer, gradient height), `DiscreteGust`
  (1-cosine in time), `CombinedWind` (sum of models). `ConstantWind`,
  `ProfileWind`, `PowerLawWind` and `DiscreteGust` validate their inputs.
- `jineta/jinete/aero.py` — `body_airspeed(t, state, wind=no_wind)`: airspeed in
  body axes, `R(q)ᵀ (v − wind(t, position))`. `AirData(speed, alpha, beta)`,
  `air_data(airspeed, min_speed=1e-6)` (V, α = atan2(w, u), β = asin(v/V); angles 0
  below `min_speed`) and its inverse `airspeed_from_air_data(speed, alpha, beta)`.
- `jineta/jinete/multirotor.py` —
  - `Rotor(position, spin)`: position in FRD body axes relative to the CoM [m],
    spin ±1; frozen, position read-only.
  - `allocation_matrix(rotors, moment_constant)`.
  - `MultirotorParams` (frozen, validated): `mass`, `inertia`, `rotors`,
    `thrust_coefficient` k_T, `moment_constant` (Q/T [m]), `max_rotor_speed`,
    `rotor_drag_coefficient`, `body_drag_area` [CdA_x, CdA_y, CdA_z],
    `reference_density` (1.225). Cached read-only `allocation` / `allocation_inv`.
    Methods: `max_rotor_thrust`, `wrench(thrusts)`, `rotor_thrusts(wrench)`
    (clipped), `rotor_speeds_for(thrusts)` (at the reference density).
  - `Multirotor(params, density=sea_level_density, wind=no_wind, contact=None)`:
    holds `rotor_speed_command` (starts at zero) and a `RigidBody`;
    `derivative(t, state)` and `force_moment(t, state)` (thrust + reaction torques
    via the mixer, rotor drag, body drag, plus the contact model if any; all in
    body axes).
- `jineta/jinete/control.py` —
  - `RateGains`, `RateController(params, gains, dt)`: `update(rate_command,
    thrust_command, state) -> rotor speeds`, `reset()`.
  - `AttitudeGains`, `AttitudeController(gains)`: `update(attitude_command, state)
    -> rate command`.
  - `VelocityGains` (kp, ki, integral_limit, max_tilt, thrust_range),
    `VelocityController(params, gains, dt)`: `update(velocity_command, yaw_command,
    state) -> (attitude command, total thrust)`, `max_thrust`, `reset()`.
  - `LandDetection(takeoff_speed=0.2, max_speed=0.1, thrust_fraction=0.7,
    hold_time=0.5)` (validated).
  - `PositionGains(kp)` (phase 16: PX4's MPC_XY_P, MPC_Z_P units),
    `PX4_POSITION_GAINS` (0.95, 0.95, 1.0).
  - `MultirotorGains(rate, attitude, velocity, land=LandDetection(),
    position=PX4_POSITION_GAINS)`.
  - `Autopilot(vehicle, gains, dt, landed=False)`: callable `pre_step` hook with
    `velocity_command`, `yaw_command` and `landed`; runs the three loops and writes
    the vehicle's `rotor_speed_command` (zero while landed); `reset()` clears the
    integrators and the landing timer.
  - `RatePilot(vehicle, gains, dt, thrust_command, rate_command, landed=False)`:
    callable `pre_step` hook through the rate loop alone (collective thrust [N],
    body rates [rad/s]); while landed the integral is held at zero; takes off
    when the thrust exceeds the weight; `reset()`.
- `jineta/jinete/px4.py` — PX4's rate loop and allocation (phase 14b; PX4 main
  at b5f21ea): `PX4RateParams(p, i, d, ff, k, integral_limit,
  yaw_torque_cutoff, gyro_cutoff, dgyro_cutoff, thrust_model_factor)` (PX4's
  defaults; `kp`, `ki`, `kd`, `feedforward`, `limit`, `scaled(factor)`;
  phase 15: `to_px4()` and `from_px4(values)` by PX4's names, `PX4_NAMES`,
  `px4_parameter_names()`),
  `PX4RateController(params, px4, dt)` (`filter(gyro)`, `torque(setpoint,
  rate, landed)`, `update(setpoint, thrust, gyro, landed)` -> relative
  thrusts, `reset(rate)`), `PX4RatePilot(vehicle, px4, dt, thrust_command,
  rate_command, landed, gyro_noise, rng)`; `butterworth`, `alpha`,
  `dgyro_alpha`; `Allocation.of(params)` (`outputs(control)` -> (relative
  thrusts, unallocated torque)), `allocate(mix, control)` (the sequential
  desaturation without airmode), `saturation_flags`, `allocation_scale`;
  from `riendas.thrust`: `effectiveness`, `normalized_mix(matrix,
  normalize_rpy)`, `mix`, `relative_thrusts`, `thrust_scale`,
  `normalized_thrust`, `thrust_newtons`, `hover_thrust`, `motor_signal`,
  `relative_thrust`; the axes `ROLL` ... `THRUST_Z`, `MINIMUM_YAW_MARGIN`,
  `INTEGRAL_ERROR_SCALE`.
- `jineta/jinete/profiles.py` — `flu_to_frd(vector)`, `IRIS` (PX4 SITL Iris, sources
  in the comments), `IRIS_RATE_GAINS`, `IRIS_ATTITUDE_GAINS`, `IRIS_VELOCITY_GAINS`,
  `IRIS_GAINS`, `IRIS_LANDING_GEAR` (the corners of its PX4 collision box),
  `IRIS_HITBOX` (13 spheres) and `IRIS_BOUNDING_SPHERE`, `SMALL_FIXED_WING`
  (generic small fixed-wing UAV, Aerosonde-class open data),
  `SMALL_FIXED_WING_PROPULSION` (its motor and propeller),
  `SMALL_FIXED_WING_AUTOPILOT` (design choices of its autopilot). The profiles by
  name: `MULTIROTOR_PROFILES` (`"iris"` → `MultirotorProfile(params, gains, gear,
  hitbox)`) and `FIXED_WING_PROFILES` (`"small_fixed_wing"` →
  `FixedWingProfile(params, propulsion, autopilot)`).
- `jineta/jinete/fixed_wing.py` — `ControlSurfaces(elevator, aileron, rudder)`,
  `FixedWingParams` (frozen, validated; mass, inertia, S, b, c, e and the
  derivatives; `aspect_ratio`), `stall_blend`, `lift_coefficient`,
  `drag_coefficient`, `aero_force_moment(params, airspeed, rates, surfaces,
  density)` → (force, moment) in body axes; `FixedWing(params, propulsion=None,
  density, wind)` the vehicle (commands `surfaces`, `throttle`; `force_moment` =
  aerodynamics + thrust along x + rolling moment −Q; `derivative`).
- `jineta/jinete/propulsion.py` — `PropulsionParams` (D, K, R, i0, V_max, C_T and C_Q
  fits; frozen, validated), `PropellerOutput(thrust, torque, rotor_speed)`,
  `rotor_speed(params, axial_speed, throttle, density)` (torque balance, Ω ≥ 0) and
  `propeller_thrust_torque(...)`.
- `jineta/jinete/trim.py` — `Trim(state, surfaces, throttle, alpha, beta)` (state
  read-only), `level_flight_state(aircraft, speed, alpha, beta, altitude, course)`,
  `longitudinal_estimate(aircraft, speed, altitude)` (textbook α, elevator,
  throttle) and `trim_level_flight(aircraft, speed, altitude=100, course=0,
  tolerance=1e-9)`.
- `jineta/jinete/stability.py` — `jacobian(func, x)` (central differences),
  `Mode(eigenvalue, lateral)` (`natural_frequency`, `damping_ratio`, `oscillates`,
  `period`), `dynamic_modes(matrix)`, `AircraftModes` and `classify_modes(modes)`
  (short period, phugoid, roll, Dutch roll, spiral).
- `jineta/jinete/fixed_wing_control.py` — `AutopilotDesign` (limits, bandwidths,
  damping; validated), `AutopilotGains`, `design_gains(aircraft, trim, design)`,
  `wrap_angle`, `FixedWingAutopilot(vehicle, trim, design, dt)` (callable
  `pre_step`; `course_command`, `altitude_command`, `airspeed_command`; `reset()`)
  and `orbit_course(position, center, radius, clockwise=True, gain=2)`.
- `jineta/jinete/contact.py` — `LandingGear(points, stiffness, damping, friction,
  slip_speed)` (frozen, validated, points read-only; `from_damping_ratio(points,
  mass, sink, damping_ratio, friction, slip_speed)`), `contact_forces(gear, state,
  floor_z=0)` → (force, moment) in body axes, `GroundContact(gear, floor_z=0)`
  (callable force model), `box_bottom_corners(size)`, `resting_height(gear,
  mass)`.
- `jineta/campo/indoor.py` — `Box(center, size, yaw=0)` (`to_local`,
  `signed_distance`), `Cylinder(base, radius, height)` (`signed_distance`),
  `Room(size)` (`center`, `clearance`, `wall_clearance` (no floor), `contains`),
  `box_distance(local_points, half_size)`. Frozen, validated, arrays read-only; one
  point or many.
- `jineta/jinete/hitbox.py` — `Hitbox(centers, radii)` (frozen, validated,
  read-only; `extent(direction)`, `reach` (phase 16), `contains(points)`),
  `union(*hitboxes)`,
  `disc_reach(center, radius, thickness=0)`, `box_corners(size)`,
  `bounding_sphere(rotor_hubs, propeller_radius, body_points,
  propeller_thickness=0)`, `rotor_spheres(rotor_hubs, propeller_radius,
  propeller_thickness)`, `box_spheres(size, divisions)`. The Iris's: `IRIS_HITBOX`
  (13 spheres), `IRIS_BOUNDING_SPHERE`, `IRIS_PROPELLER_RADIUS`,
  `IRIS_PROPELLER_THICKNESS`, `IRIS_COLLISION_BOX`; `MultirotorProfile` has a
  `hitbox`.
- `jineta/campo/gates.py` — `RectangularGate(center, yaw, width, height,
  thickness)`, `CircularGate(center, yaw, radius, thickness)` (frozen, validated;
  `to_local`, `in_opening(u, v)`, `signed_distance` to the frame, `crossing(start,
  end)`), `Crossing(fraction, point, forward)`, `Gate` (either type).
- `jineta/campo/course.py` — `Course(name, room, start, start_yaw, gates,
  obstacles, time_limit)` (`start_state(rest_height)`, `monitor(...)`,
  `referee(...)` from a hitbox and gear), `load_course(path)`,
  `course_from_dict(data, ways=True)`, `course_to_dict(course)` (its
  inverse: a file's contents), `CourseError` (a `core.strict.FileError`).
  The format is in its docstring. Phase 15: `check_ways(course)` (frames and
  ways; `CLEAR_WAY` 0.5 m, `SPACING` 0.05 m), `Fit(where, clearance, what)`,
  `drone_fit(course, centers, radii, rest_height)`, `check_fit(...)`. Phase 21:
  `draft_course(data)`, `course_problems(course)`, `course_yaml(data, comments)`.
- `courses/first_course.yaml` — the first course.
- `jineta/campo/referee.py` — `GatePass(gate, time, point)`, `Referee(gates,
  monitor, time_limit)`: callable `stop`; `status` ("flying", "finished",
  "crashed", "timeout"), `passes`, `end_time`, `next_gate`, `lap_time`, `reset()`.
- `jineta/campo/collision.py` — `Collision(kind, index, time, position)`,
  `CollisionMonitor(room, obstacles, sphere_centers, sphere_radii, floor_points,
  gates=())`: `margins(state)` ([room, obstacles..., gates..., floor], negative =
  touching), callable `stop` (`collision`, `airborne`), `reset()`; walls,
  obstacles and gates also checked along the spheres' straight moves between
  samples (conservative advancement, `SWEEP_TOLERANCE` = 1 µm). `Obstacle`
  protocol (anything with `signed_distance`).
- `jineta/atalaya/kalman.py` — `predict`, `update` (returns the innovation and its
  covariance too), `nees`, `constant_velocity_transition`,
  `white_noise_acceleration`, `piecewise_white_acceleration`, `alpha_beta_gains`.
- `jineta/atalaya/estimator.py` — `Sensors` (IMU noise densities, biases, motion
  capture noise and delay; validated), `MOCAP_LAB`, `specific_force(previous,
  states, dt)`, `BatchEstimator(sensors, n, dt)` (`reset(drones, states, rng)`,
  `step(previous, states, rng)` → the estimate (n, 13), `estimate`, `alpha`,
  `beta`, `delay`).
- `jineta/jinete/proximity.py` — `GroundEffect(floor_z, min_height)`,
  `ground_effect_factor(radius, height, thrust, inplane_speed, density,
  min_height)`. `Multirotor(..., motor_lag, ground_effect)` (`state_size`,
  `initial_state`, `rotor_speeds`), `motor_derivative`, `lag_derivative`;
  `MultirotorParams.motor_time_constant_up` / `_down`, `propeller_radius`.
- `jineta/escuadron/` — the batch engine (conventions in section 3):
  - `quaternion.py` — `to_matrix`, `derivative`, `normalize`, `multiply`,
    `conjugate`, `to_rotation_vector`, `from_rotation_vector`, `from_matrix` on
    stacks (..., 4).
  - `rigid_body.py` — `BatchRigidBody(mass, inertia, force_moment)` with
    `derivative(t, states)` (n, 13 or more), `set_bodies` (one mass and inertia
    per body); `BatchForceMomentModel`, `zero_force_moment`,
    `normalize_attitudes`.
  - `multirotor.py` — `BatchMultirotor(params, n, density, wind, contact,
    motor_lag, ground_effect)`: `rotor_speed_command` (n, rotors),
    `derivative`, `force_moment`, `state_size`, `initial_state`,
    `rotor_speeds`, `set_parameters(drones, **values)`, `drone_params(i)`,
    `per_drone`; `PER_DRONE`.
  - `contact.py` — `contact_forces(gear, states, floor_z)`,
    `BatchGroundContact(gear, floor_z)`.
  - `control.py` — `rotor_speeds_for_wrench`, `BatchRateController`,
    `BatchAttitudeController`, `BatchVelocityController` (each `(params, gains,
    dt, n)` with `reset(drones)` where they have memory; the velocity loop's
    `update(..., feedforward)` and `anti_windup`, PX4's, phase 16), `BatchAutopilot(vehicle,
    gains, dt, landed)` (`velocity_command` (n, 3), `yaw_command` (n,), `landed`
    (n,), `still_time`; callable `(t, states)`; `reset(drones)`),
    `BatchRatePilot(vehicle, gains, dt, landed)` (`thrust_command` (n,),
    `rate_command` (n, 3), `landed` (n,); callable `(t, states)`;
    `reset(drones)`); `Drones` (None, a mask or indices).
  - `px4.py` — PX4's rate loop for n drones (phase 14b):
    `BatchPX4RateController(params, px4, dt, n)` (`k_factor` (n,), `update(
    setpoints, thrusts, gyros, landed)`, `reset(drones)`),
    `BatchPX4RatePilot(vehicle, px4, dt, landed, gyro_noise, rng)`,
    `allocate(mix, controls)`.
  - `collision.py` — `BatchCollisionMonitor(room, obstacles, sphere_centers,
    sphere_radii, floor_points, n, gates)`: callable `(t, states, drones)`,
    `margins`, `collided`, `check`, `time`, `position`, `airborne`, `kinds`,
    `collision(i)`, `reset(drones)`.
  - `referee.py` — `BatchReferee(gates, monitor, time_limit)`: callable
    `(t, states)`, `status` (codes `FLYING`, `FINISHED`, `CRASHED`, `TIMEOUT`;
    words in `STATUS_NAMES`), `end_time`, `passed`, `pass_time`, `pass_point`,
    `ended`, `next_gate` (-1 when none), `lap_time`, `passes(i)`, `status_name(i)`,
    `reset(drones)`; `forward_crossings(gate, start, end)`; `batch_referee(course,
    sphere_centers, sphere_radii, floor_points, n)`.
  - `simulation.py` — `BatchFlight(vehicles, referee, dt, start)`: `states`
    (n, state size), `clock` (n,), `step(controller, also=None)` (returns the
    laps that ended in that step; `also`: drones whose lap ended that fly on),
    `reset(drones, start)`; `BatchController`.
- `jineta/picadero/` — the training layer (conventions in section 3):
  - `spaces.py` — `BoxSpace(low, high)` (float32; `shape`, `contains`,
    `sample(rng, n)`), `ActionLimits(thrust_min, thrust_max, max_rate)`
    (`space`, `commands(actions)`, `actions(thrust, rates)`),
    `autopilot_envelope(params, gains)`, `opening_points(gate)`,
    `closest_points(shape, points)`, `Surroundings(room, shapes, nearest=4)`
    (`size`, `points(positions)`, callable `(positions, to_body)`),
    `Observer(gates, lookahead=2, surroundings=None, finish_flag=False)`
    (`size`, `space`,
    `targets(next_gate)`, callable `(states, next_gate, previous_action)`);
    `ACTION_SIZE`.
  - `reward.py` — `RewardWeights(progress=1, gate=1, crash=5, time=0, stop=1,
    overrun=0)` (`total`), `RewardTerms` (progress, gate, crash, time), `Reward(gates,
    weights, dt)` (`terms(...)`, callable), `episode_end(status)` →
    (terminated, truncated).
  - `env.py` — `CourseEnv(course, n=1, profile, limits, weights, dt=0.01,
    action_repeat=2, lookahead=2, nearest=0, margin=0, realism=Realism(),
    stop=None)`: `reset(seed, options)`, `step(action)` (info:
    `final_observation`, `final_state`, `final_clock`, `crash_time`,
    `crash_point`, `crash_check`, `status`, `lap_time`, `episode_return`,
    `episode_steps`), `close()`, `observation_space`,
    `action_space`, `step_time`, `np_random`; `flight`, `pilot`, `observer`,
    `reward`, `start`, `vehicles`, `estimator`, `delays`, `ring`, `stopping`,
    `outcome`. It refuses a drone that does not fit the course with its
    margin (`campo.course.check_fit`, phase 15).
  - `drone.py` — drone files (phase 15; format in the module): `Drone(name,
    profile, px4, ranges, sources)` (`same_as`), `load_drone(path)`,
    `drone_from_dict(data, folder)`, `drone_to_dict(drone)`, `px4_file(data,
    folder)`, `IRIS_DRONE`, `DroneError`, `SECTIONS`, `DEFAULT_SOURCES`,
    `PRESETS` (narrowed, phase12, none).
  - `px4_parameters.py` — a real drone's PX4 parameters (phase 15):
    `read_parameters(path)` (QGroundControl's .params, PX4's airframe
    files), `rate_loop(values)`, `px4_mix(values, count)`,
    `check_geometry(values, params)`, `notes(values, params)`,
    `NOT_MODELLED`, `MIX_TOLERANCE` (0.05), `HOVER_TOLERANCE` (0.05),
    `CA_DEFAULTS`, `ParameterFileError`.
  - `world.py` — what an agent was trained in (phase 15): `World(course,
    drone, realism, stop, nearest)` (`env_kwargs()`, `nominal()`),
    `world_info`, `world_of(agent, course)`, `world_to_dict`,
    `world_from_dict`, `realism_to_dict`, `realism_from_dict`,
    `realism_for(drone, realism)`, `realism_label`, `realism_from_label`,
    `WORLD_KEY`.
  - `realism.py` — `Realism(motor_lag, ground_effect, sensors, latency,
    randomization, autopilot)` (`latency_steps`, `max_latency_steps`),
    `IDEAL`, `LAB`, `RANDOMISED_LAB`, `PX4_LAB`, `RANDOMISED_PX4_LAB`.
  - `randomization.py` — `Randomization` (ranges, `rate_loop` included;
    `draw(params, rng, k)` → the drones' numbers and latencies,
    `draw_rate_loop(rng, k)`, `max_latency`), `NONE`, `NARROWED`.
  - `finish.py` — `StopAfterFinish(window, speed, tilt, rate)` (`stopped`).
  - `parallel.py` — `ParallelEnv(make_env, workers)`, `SerialEnv`,
    `make_parallel`, `CourseEnvPart`, `CourseSetEnvPart`, `worker_seed`,
    `WorkerError`.
  - `baseline.py` — `BaselineSettings(cruise, lateral_accel, braking_accel,
    lookahead, approach, takeoff_height)` (one value or one per drone),
    `GatePath(points)` (`through(course, approach, takeoff_height)`, `point_at`,
    `closest`, `length`, `turns`), `PathGuidance(course, settings, n, path=None)`
    (`commands(states)`, `speed_limit(s)`, `reset(drones)`), `BaselinePilot`,
    `baseline_flight`, `fly_baseline` (statuses, lap times, clearances, flight),
    `sweep(course, ...)` → `SweepResult(best, lap_time, tried, robust,
    lap_times)` (`profile`, phase 15), `BaselineAgent(env, settings)` (the baseline through an
    environment's interface, `act`).
  - `imitation.py` — a policy started as a copy of a teacher (phase 15b;
    any teacher, phase 16): `fit_actions(observations, actions, rng,
    epochs, hidden, log_std)`, `imitate(env, act, seed, steps, epochs,
    noise)` (its agent's info: `steps`, `demonstrations`).
  - `plan.py` — the automatic teacher's path (phase 16): `SmoothPath(
    waypoints, start_tangent, end_tangent)` (`s`, `points`, `tangents`,
    `curvatures`, `length`, `at(s)`, `waypoint_s()`), `plan_path(course,
    profile, margin)` → `CoursePath(path, gate_s, entries, pushed,
    clearance)` (`finish_s`; `polyline(spacing)`, points to draw, phase 17), `Gap`, `stop_run`, `PlanError`; `UP`, `STEP`
    (1 cm), `ENTRY_STEPS`, `MAX_REPAIRS` (30).
  - `schedule.py` — its timing (phase 16): `Budget(thrust_high,
    thrust_low, max_tilt, rotor_drag, body_drag, jerk)` (`of(drone)`,
    `drawn(profile, ranges)`, `drag(v)`, `thrust_to_weight`),
    `interval(c, t, budget)`, `Schedule(plan, budget, rest)` (`speed`,
    `along`, `time`, `limit`, `acceleration`; `time_at`, `speed_at`,
    `gate_times`, `finish_time`, `end_time`); `SPEED_CAP`, `BISECTIONS`;
    phase 17: `teacher_schedule(plan, budget)` (the teacher's: at rest half
    way down the stop run), `plan_words(course, drone)` (the path to draw
    and a line about it, or the refusal); phase 20: `ScheduleFamily`
    (`mix(thrust)` → `DroneSchedules`), `teacher_family`, `thrust_span`,
    `scheduled_thrust`, `RESERVE` (0.175).
  - `teacher.py` — the automatic teacher (phase 16): `AutoTeacher(env,
    schedule, ranges)` (`commands(states)`, `act`, `progress`, `lead`,
    `kick`), `teach(env, seed, noise)` (its copy; info
    `teacher_lap_time`, `teacher_thrust_to_weight`), `thrust_per_mass`,
    `headings`; `WINDOW` (1 m), `STEEP`, `DEMONSTRATED_LAPS` (1.5); phase
    17: `learn(course, drone, steps, out, agent, n, workers, stop, seed,
    record, report, realism)` (the whole recipe, section 3),
    `teacher_lab(drone)`, `TEACHER_PPO`, `TEACHER_EXPLORATION`,
    `TEACHER_WEIGHTS`, `DEMONSTRATORS` (96), `TEACHER_SEED` (17),
    `MEASURE_SEED` (12345); phase 20: `demonstrators(realism)`,
    `PACED_DEMONSTRATORS` (384).
  - `gymnasium_adapter.py` — `CourseGymEnv(course, **env)` (`gymnasium.Env`,
    one drone), `CourseVectorEnv(course, n, **env)` (`VectorEnv`, same-step
    autoreset), `to_box`, `EPISODE_KEYS`. Needs Gymnasium; nothing imports it.
  - `training.py` — `fly(agent, env, rng=None, record=False, seed=0)` (with
    `record`: every drone's lap, gate passes, where it touched something),
    `Evaluation`, `evaluate(agent, course, n, seed, record, **env)`,
    `DrawnEvaluation` (phase 17: `statuses`, `crossed`, `endings()`),
    `evaluate_drawn(agent, course, n, seed, record, keep, **env)` (`keep`:
    laps recorded, phase 17), `CourseSetEvaluation`,
    `evaluate_courses(agent, courses, record, **env)` (each evaluation's
    `laps` with `record`), `save_recording(out, agent, courses, laps, shape,
    info, paths)`, `record_agent(agent, course, out, n, seed, **env)`,
    `run_training(env, steps, out, judge, ..., courses, shape, judge_initial,
    paths)`, `train(course, steps, out, n, seed, settings, weights,
    evaluate_every, agent, nearest, margin, report, workers, realism, stop,
    judged_by, record=True, drone, judge_initial, path)` (the last update
    judged too; with `judge_initial` the starting agent as iteration 0,
    phase 15b; `path`: the planned path in its recordings, phase 17),
    `endings(status, crossed)`, `after_finish(counts, n)` (phase 17),
    `random_courses(count, seed)`, `train_random(steps, out, k, n,
    renew_every, nearest, ..., workers, record=True, drone)` (an agent keeps
    its world, `world.world_info`; phase 15); `TRAINING_WEIGHTS`
    (time 0.25), `TRAINING_MARGIN` (0.05), `LOG_COLUMNS`, `VALIDATION_SEED`
    (1000), `TEST_SEED` (2000), `RECORDED_LAPS` (8), `LAPS_FOLDER`,
    `AGENTS_FOLDER`.
  - `courses.py` — `CourseRanges` (what a random course may be),
    `random_course(rng, ranges, name)`, `gate_count`, `CourseSetEnv(make_course,
    k, n, renew_every, **env)` (k courses of n drones, renewed in turn, with
    `CourseEnv`'s shape).
  - `recording.py` — recorded laps (phase 13; format in the module):
    `DroneShape`, `drone_shape(profile)`, `Lap` (`STATUSES`: a lap
    `standing` is a preview's, phase 15), `Recording`,
    `laps_from_flight(result, drones, labels, course)`, `recording_to_dict`,
    `recording_from_dict`, `write_recording(folder, name, recording)` (whole
    or not at all), `read_recording(path)`, `recording_files(folder)`;
    phase 17: `Recording.paths` (the planned path of each course, or None),
    `crossed_finish(lap, gates)`.
- `jineta/doma/` — learning (conventions in section 3):
  - `network.py` — `MLP(weights, biases)` (`create(sizes, rng, output_gain)`,
    `sizes`, `parameters`, `forward` → (outputs, cache), `backward(cache,
    grad)`, `state`, `from_state`), `orthogonal`, `Adam(parameters,
    learning_rate, beta1, beta2, epsilon)` (`step(grads)`, `state`,
    `load_state`), `clip_by_global_norm`, `save_arrays`, `load_arrays`.
  - `policy.py` — `RunningNormalizer(size, clip=10, epsilon=1e-8)` (`update`,
    callable, `state`, `from_state`), `gaussian_log_prob`,
    `gaussian_log_prob_gradients`, `gaussian_entropy`, `GaussianPolicy(network,
    log_std)` (`create`, `parameters`, `mean`, `sample`, `entropy`),
    `Agent(normalizer, policy, value, info)` (`create`, `act`, `values`,
    `widened`, `save`, `load`).
  - `ppo.py` — `PPOSettings` (rollout_steps 64, epochs 5, minibatch 4096,
    gamma 0.99, gae_lambda 0.95, clip 0.2, learning rate 3e-4 annealed,
    max_grad_norm 0.5, entropy 0, hidden (64, 64), log_std -0.5,
    freeze_normalizer False: phase 15b), `gae`,
    `Rollout`, `Episodes`, `PPO(env, settings, seed, agent, episode_info)`
    (`collect`, `update`, `learn(steps, callback)`, `steps`, `agent`).
- `tribuna/` — the viewer of recorded flights (phase 13; outside `jineta/`):
  - `run.py` — `Run(folder)` (`poll()`: new recordings in the run's order;
    `log()`: a `LogSeries` on the run's axis; `positions()`; `stages()`;
    `errors`), `read_log`.
  - `geometry.py` — `Mesh(points, faces, lines)` (VTK's flat layout),
    `cell_lists`, `merge`, `block`, `column`, `rectangular_frame`,
    `circular_frame`, `gate_frame`, `obstacle`, `room_edges`, `floor_grid`,
    `CourseMeshes`, `course_meshes`, `disc`, `DroneMeshes`, `drone_meshes`,
    `sphere`, `hitbox_mesh`, `overview_camera`; for the page `triangles`,
    `segments`, `surface_json`, `lines_json`.
  - `preview.py` — `preview(course, drone)`: a recording of the drone
    standing on the course's start (phase 15), with the teacher's path and
    a line about it in its info (`plan`, phase 17).
  - `film.py` — the viewer filmed (phase 17): `Key(time, position,
    target)`, `ease`, `view_at(keys, t)`, `orbit(target, radius, height,
    start_deg, end_deg, seconds, steps)`, `Shot(seconds, recording, keys,
    caption, card, start, speed, plan, hitbox)`, `frame_count`,
    `card_html`, `film(shots, folder, fps, size, browser)` (Playwright),
    `encode(folder, out, fps)`, `gif(video, out, start, seconds, width)`
    (ffmpeg); the page's `/?film` (`window.tribuna.film(dt, view)`).
  - `server.py` — `Feed(path or recording)` (`poll(known)`, `recording(i)`, `course(i, c)`,
    `drone(i)`, `log()`), `summary`, `course_json`, `drone_json`, `course_id`,
    `shape_id`, `plain`, `handler_for(feed, web, models)`, `start(path, port, web)`;
    `CONTENT_TYPES`, `WEB`. Endpoints: `/api/poll?known=k`,
    `/api/recording?index=i`, `/api/course?index=i&course=c`,
    `/api/drone?index=i`, `/api/log`, `/models/<file>` and the page's files.
  - `__main__.py` — `python -m tribuna <run | replay | recording |
    course.yaml> [--drone drone.yaml] [--browser] [--port N]`; `window(url)`
    (pywebview; False when it cannot open one).
  - `app/` — the React sources. `src/App.jsx` owns the screen, shell
    and keys. `feed.js` reads the run, `playback.js` plays it, `engine.js`
    places the drones and camera, `scene/` draws the room and steps the
    film, `panels/` shows the controls, laps and charts.
  - `web/` — the build from Vite (`index.html`, `assets/page.js`,
    `assets/index.css`, `LICENSES.txt`, `build.json`).
  - `models.py` — `catalogue`, `model_for`, `read_glb` and the node
    readers. `models/` holds both drones and their sources and licences
    in `models.json`. `tools/drone_models.py` makes them from Gazebo.
- `riendas/` — from a trained policy to PX4 (phase 14; outside `jineta/`; only
  `mavlink.py` and what uses it import pymavlink; `thrust.py` moved to
  `jineta/jinete/px4.py` in phase 14b):
  - `observation.py` — `observer_for(course, agent)`, `observe(observer,
    state, next_gate, previous_action)` (float32); `DEFAULT_LOOKAHEAD`.
  - `pilot.py` — `Pilot(agent, course, profile, limits, period, safety, stop,
    margin)`: `update(t, state)` -> `Command | None`, `expired(now)`,
    `abort(reason, ending)`, `lap(label)`, `status`, `reason`, `ending`,
    `start`; `Command(time, action, force, thrust, rates)`, `Safety(max_tilt,
    stale_after)`; `HOLD`, `KILL`, `LAND`.
  - `mavlink.py` — `Link(address)`: `poll()`, `heartbeat()`, `command()`,
    `request_odometry()`, `set_mode()`, `arm()`, `disarm(force)`,
    `setpoint(thrust, rates, stamp)`, `set_parameter()`; `OffboardFlight(link,
    pilot, rate, warmup, odometry_rate, timeout, spoolup, align, clock, sleep)`
    `.run()`, `.end(ending)`; `set_parameters`, `state_from_odometry`,
    `px4_custom_mode`, `px4_modes`, `encode_parameter`, `decode_parameter`,
    `OffboardError`; PX4's mode numbers, `FORCE_DISARM`, `RATES_AND_THRUST`,
    `SITL_CONNECTION`.
  - `standin.py` — `StandIn(course, address, profile, motor_lag,
    ground_effect, dt, offboard_loss, heartbeat_period, origin, heading,
    unknown, px4, sensors, latency, seed)`: `advance(dt)`, `run(seconds)`,
    `reported()`, `latencies`, `late`, `events`, `parameters`; `summary`;
    `stand_in_for(world, address)` (phase 15); `python -m riendas.standin
    [--agent A | --motor-lag --ground-effect --px4-loop --sensors --latency S
    --lab] [--course] [--drone]` (the latency: the total from a sample).
  - `sih.py` — `sih_parameters`, `px4_parameters`, `parameters`,
    `drone_parameters(drone)` (with its rate loop, phase 15),
    `hover_rotor_speed`, `INTEGER_PARAMETERS`; `python -m riendas.sih
    [--drone]`.
  - `frame.py` — `StartFrame(px4_start, course_start)`, `yaw_of`.
  - `hover.py` — the hover thrust measured in flight (phase 20):
    `HoverThrustEstimator` (PX4's filter), `HoverPilot` (climb, settle, hover,
    land), `hover_range(world)`, `check_hover_thrust(world, value)`,
    `heavier(world, value)`.
  - `steps.py` — `step_metrics`, `fly_steps`, `StepResponse`; `python -m
    riendas.steps`.
  - `px4log.py` — `extract(path, windows)`: PX4's rate loop cycle by cycle
    from its ULog (pyulog); `python -m riendas.px4log <log> <out.npz>
    --windows a:b ...`.
  - `__main__.py` — `python -m riendas [--agent] [--course] [--connection]
    [--out] [--warmup] [--timeout] [--align] [--hover | --hover-thrust N]`:
    a lap through PX4 (or the hover that measures the drone), recorded in
    `runs/riendas/<time>`, in the agent's world (`agent_world(agent,
    course)`, phase 15).
  - `SITL.md` (PX4 in WSL2), `FIRST_FLIGHTS.md` (the first real flights).
- `taller/` — the builder (phase 15; outside `jineta/`): `check.py`
  (`check(paths)`, `read`, `kind_of`, `describe_drone`, `describe_course`,
  `describe_fit`, `thrust_to_weight`, `drawn_thrust_to_weight`,
  `template`), `__main__.py` (`python -m taller check <files> | new
  course|drone <file> | train <course> <drone>`), `train.py` (phase 17:
  `run(course_file, drone_file, out, steps, workers, swarm, seed, say,
  measured)`, `default_workers`, `default_out`, `measured_words`; `STEPS`
  (737 280), `MEASURED` (256), `SWARM` (64), the stages `1_teacher`,
  `2_training`, `3_policy` and `policy.npz`).
- `estribo/editor.py` — what the course editor asks (phase 21): `QUESTIONS`
  ("course:open", "course:judge", "course:pace", "course:drone", "course:random",
  "course:fly"), each `(app, arg)` → a reply; `contents(course)`,
  `first_comments(text)`, `selected_drone(app)`, `fit_problems(course, drone)`;
  `FLOWN` (16).
- `tribuna/app/src/editor/` — its screen (phase 21): `course.js`, `editor.js`,
  `EditorScene.jsx`, `CourseEditor.jsx` (section 5); `window.pista` is what its keys
  and its test read of the camera.
- `jineta/guarnes/` (phase 22) — `solids.py`: `Solid(name, kind, size, position, mass,
  yaw, upright, role)` (`volume`, `rotation`, `inertia`, `half`), `MassProperties`,
  `parallel_axis`, `mass_properties(solids)`. `battery.py`: `usable_curve()`,
  `Battery(cells, capacity, rating)` (`resistance`, `max_current`, `voltage(used)`,
  `energy(used)`). `powertrain.py`: `Row`, `Pair` (`resistance`,
  `working_resistance`, `thrust_coefficient`, `moment_constant`, `coefficients()`,
  `speed(volts, throttle, extra)`, `current(speed)`, `inertia`, `lag(speed)`),
  `full_speed`, `full_current`, `sag`, `charge_left_at`, `hover_speed`,
  `hover_power`, `hover_minutes`, `ROTOR_DRAG`. `tuning.py`: `authority(params)`,
  `Margins`, `margins(params, px4, axis, step)`, `design(params)`,
  `max_tilt(crossover)`, `thrust_floor(thrust_to_weight)`. `catalog.py`:
  `read_catalog(data)`, `catalog()` -> `Catalog(frames, pairs, batteries, loads,
  autopilot, builds)`. `build.py`: `Place`, `Load`, `Recipe` (`to_dict()`),
  `recipe_from_dict`, `assemble(recipe)` -> `Assembly` (`solids`, `body`, `params`,
  `rate_loop`, `roll`, `problems`, `thrust_to_weight`), `hover_shares`,
  `contents(made, name)`, `drone_yaml(data, comments)`. `look.py` (phase 22b):
  `read_frame`, `read_pair` (a part's `look`), `look_of(assembly)`.
- `tribuna/app/src/parts/` (phase 22b) — `shapes.js` (`loft`, `turned`, `bar`, `block`,
  `sheet`, `rounded`, `finished`, `volume`, `Pieces`), `materials.js` (`material(name,
  look)`, `twill`, `studio`, `paint`), `rotor.js` (`motor`, `propeller`, `twist`),
  `frame.js` (`frame`, `openings`, `truss`), `boards.js` (`battery`, `autopilot`,
  `controllers`, `computer`, `box`), `drone.js` (`partsOf(look)` for the hangar,
  `assembled(look, detail)` for the others, `detailOf(k, count)`). Python's side:
  `tribuna.models.look_for(shape)`.
- `estribo/hangar.py` — what the hangar asks (phase 22): `QUESTIONS` ("hangar:parts",
  "hangar:open", "hangar:judge").
- `tribuna/app/src/hangar/` — its screen (phase 22; section 5); `editor/widgets.jsx`
  has the field and the button both screens use; `window.nave` is what its keys and
  its test read of the camera.
- `drones/iris.yaml` — the Iris as a drone file (the template; equal to the
  code's); `drones/x500.yaml` — the Holybro X500 (phase 15).
- `policies/first_course.npz` — the policy of phase 11 on the first course
  (3.235 s; trained on the author's computer).
- `policies/px4_course.npz` — the first policy over PX4's rate loop (phase
  14b; trained in Claude's workspace): 31 % of the narrowed randomised lab's
  drones, 3.395 s over PX4's loop alone.
- `policies/teacher_x500_first.npz`, `teacher_x500_random.npz`,
  `teacher_iris_first.npz` (phase 17): the automatic teacher's recipe on the
  author's computer (phase 16): the X500 on the first course after 2.95 M
  steps (98.8 % of the 256 measuring drones, 6.83 s, closest 13.7 cm); the
  survey's X500 on its random0 (97.7 %, 7.63 s) and Iris on the first
  course (96.9 %, 5.92 s), 0.74 M steps each. Each keeps its world;
  measured again in Claude's workspace with the same numbers.
- `policies/thrust_x500_first.npz`, `thrust_iris_first.npz` (phase 20): the
  same recipe with the hover thrust, each drone at its own pace, on the first
  course after 2.95 M steps (seed 0, the author's computer): of the 256
  measuring drones, 98.8 % in 6.12 s (closest 13.7 cm) and 100 % in 5.68 s
  (17.8 cm). Measured again in Claude's workspace with the same numbers.
- `docs/demo/jineta_demo.mp4` (68 s, 1280 x 720, 11.4 MB) and
  `jineta_demo.gif` (its policy shot, 800 px, 7 MB): `python -m
  examples.demo` (phase 17, filmed again in phase 18).
- `tests/data/px4_sitl_rate_loop.npz` — PX4's rate loop logged in SITL
  (1105 cycles of a roll step, a yaw step and a lap; `riendas.px4log`).
- Tests (1721 at the end of phase 22b, including the page's JavaScript tests as
  one pytest test, with optional dependencies as in section 2):
  - integrators (2): RK4 exact on free fall; Euler's error shrinks with dt.
  - rotation (5): 90° about z maps North to East; proper orthogonal matrix; steady
    spin about a principal axis; constant torque spins up linearly; torque-free
    motion conserves energy and angular momentum.
  - rigid body (10): no forces is free fall; the quaternion norm drifts without
    `post_step` and stays unit with it; `post_step=None` changes nothing; thrust
    follows the attitude (3 yaws); a free spin does not affect the fall of the
    centre of mass; rejects mass ≤ 0 (2 cases).
  - inertia (10): read-only copy, accepts lists and products of inertia, accepts
    the flat-plate limit, rejects non-physical tensors (not 3x3, asymmetric, zero
    or negative moment, triangle inequality broken — 5 cases), both bodies validate,
    body inertia cannot be changed in place.
  - point mass (13): vacuum parabola, terminal velocity, drag reduces range,
    thinner air increases range; rejects invalid mass / drag area (3 cases);
    moving with the wind feels no drag; drag depends on airspeed, not ground speed
    (headwind / still / tailwind — 3 cases); a falling body drifts to the wind
    velocity and keeps the same terminal fall speed; the wind model receives time
    and position.
  - atmosphere (12): standard ISA table at 0 / 5 / 11 / 20 km (T, p, rho, a —
    4 cases); −6.5 K/km lapse rate; constant temperature in the isothermal layer;
    pressure continuous at the tropopause; density decreasing with altitude;
    hydrostatic equilibrium `dp/dh = −rho·g0` by finite differences (3 altitudes);
    ISA density read at altitude = −z inside `PointMass`.
  - wind (37): FROM/TO convention (4 headings) and speed kept; constant wind
    (independence, returns a copy, validation); profile wind (table values, linear
    interpolation, end values, ignores time and horizontal position, components not
    angles, plugs into `PointMass`, validation); power law (reference speed,
    exponent, direction, zero at ground, constant above gradient height, exponent 0,
    4 invalid inputs); gust (zero outside, starts/ends at zero, peak in the middle,
    half at a quarter, symmetric, mean = half the peak, uniform in space,
    validation); combined wind (sum, empty = calm).
  - aero (19): body airspeed for level / yawed 90° / pitched 30° / rolled 90°
    flight (4 cases); flying with the wind feels no air; hovering in a headwind;
    rotation keeps the airspeed magnitude (20 random attitudes, seeded); the wind
    model receives time and position; α and β for known attitudes (5 cases); round
    trip V, α, β → u, v, w → V, α, β (50 random, seeded); tail first is α = 180°;
    no airspeed gives zero angles; rejects wrong sizes (2) and negative speed.
  - multirotor (17): equal thrusts give pure lift (Iris is not square but balanced);
    single-rotor wrench signs; mixer round trip (20 random, seeded); roll command
    pushes harder on the left; yaw command speeds up the ccw rotors; clipping;
    rejects all-same-spin layouts, invalid rotors (2 cases) and non-positive
    constants (4 cases); profiles are immutable; FLU→FRD; Iris front-right rotor is
    at x > 0, y > 0, above the CoM; Iris thrust-to-weight 1.896.
  - multirotor dynamics (20): hover is an equilibrium (also over 10 s); motors off
    is free fall; 10 % more speed gives 1.21× thrust; speed command clipped (too
    fast, negative); thrust scales with ISA density (3000 m); mixer moments give
    `ω̇ = M/I` (roll, pitch, yaw — 3 cases); body drag quadratic; rotor drag linear;
    rotor drag ignores axial air; rotor drag pitches the nose up (lever arm
    0.023 m); yaw rate damped by rotor drag; wind acts through the airspeed;
    attitude changes the drag; rejects invalid drag parameters (4 cases); Iris body
    drag matches the PX4 ballistic coefficient.
  - simulation (5): `pre_step` called once per step with the start-of-step time and
    state; cannot alter the history; `None` changes nothing; the command is held
    during the step (u = t sampled → left Riemann sum `dt²·n(n−1)/2`, not `T²/2`);
    motors cut at 1 s → exact free-fall parabola afterwards.
  - rate control (10): P-only rate step is the exact discrete first order (3 axes);
    gyroscopic coupling cancelled; P only leaves the steady error `d/(I·kp)` under
    a disturbance moment; the integral removes it (critically damped PI); integral
    clamp and reset; rejects invalid gains (2 cases) and a non-positive period.
  - quaternion (13): conjugate is the inverse; rotation vector round trip (3
    angles); short way (350° → −10°); q and −q give the same vector; tiny angle;
    `from_matrix` round trip (100 random, seeded) and half turns (3 axes); Euler
    angles round trip (100 random, seeded); nose up, right wing down and heading
    East point the body axes where they should.
  - attitude control (7): `ω_cmd = −kp·θ`; error in body axes from the command;
    turns the short way; rate command clipped; rejects invalid gains; roll recovery
    matches the exact discrete cascade (1e-6) and the continuous critically damped
    response (1 %); combined 30°/−20° tilt with the real gains: tilt < 1° after
    0.6 s and < 0.3° after 1 s, heading < 0.5° after 2 s, no overshoot.
  - velocity control (13): hover asks for level and the weight; heading command;
    2 m/s² North pitches the nose down by atan(a/g); tilt limit keeps the vertical
    part; total thrust limit; thrust projected on the current axis (60° roll →
    half); no thrust upside down; rejects invalid gains (3 cases); 5 m/s step
    (behaviour: no overshoot, altitude within 0.5 m); holding still in a 10 m/s wind
    tilts into it by `atan(D/mg)` (1e-5 rad); at 3000 m the rotor speed settles at
    `Ω₀·√(ρ₀/ρ)` (0.1 %).
  - fixed wing (23): no air, no load; reference condition at α = 0 exact; lift
    perpendicular to the air and drag along it (α = −5, 4, 12° — 3 cases); loads
    scale with the dynamic pressure (speed, density); lift-curve slope = C_L_alpha;
    stall blend 0 / ½ at α₀ / 1 and symmetric; lift falls past the stall and is 0
    broadside; drag polar exact and smallest at zero linear lift; static pitch
    stability (exact slope); weathercock, dihedral and side-force signs; roll, pitch
    and yaw damping exact (3 cases); control surface signs and sizes exact; mirror
    symmetry in β; profile (AR, −J_xz, frozen); rejects invalid parameters (5 cases).
  - propulsion (34): the source's reference thrust and torque (2 cases, 1e-12);
    motor torque = propeller torque (12 operating points); thrust = ρn²D⁴C_T(J)
    (2 speeds); no throttle at rest gives nothing; thrust and rotor speed grow with
    the throttle (2 speeds); thrust falls with airspeed; throttle 0 in flight
    windmills and brakes (< −20 N); full-throttle static thrust 80–84 N; throttle
    clipped; reverse flow taken as none; thinner air: less thrust, faster propeller;
    `rotor_speed` consistent; rejects invalid parameters (7 cases); profile frozen.
  - fixed-wing vehicle (16): matches the source in level flight (1e-9) and in a
    general state with wind (1e-6; F_y within 2e-3); commands start neutral; a
    glider feels only the aerodynamics; thrust along the nose and torque as a rolling
    moment; thrust follows the attitude; flying with the wind feels no air; loads
    depend on airspeed, not ground speed; density read at the current altitude;
    commands read when the forces are evaluated. Glide: the analytic glide is an
    equilibrium (4 elevators, 1e-12); its numbers; a glider released level and slow
    settles into it (V ±0.01 m/s, γ ±0.02°, α ±0.01°).
  - trim (15): an equilibrium at 4 speeds (1e-9); faster needs less α, less elevator,
    more throttle; thinner air needs more α; the aileron holds the propeller torque
    (1e-6); trimmed flight stays steady for 60 s (1e-9); a uniform wind changes the
    ground speed, not the trim; the course turns the whole trim; full throttle limits
    the level speed (32.4 m/s trims, 33 does not); trims at every speed from 15 to
    32.25 m/s (regression); the textbook estimate is close; rejects a glider and a
    speed ≤ 0; trim state read-only.
  - stability (25): Jacobian of a linear map and of a nonlinear function;
    mass-spring-damper mode exact; real modes do not oscillate; neutral directions
    left out. At 18, 25 and 30 m/s: short period vs the classic approximation (2 %);
    phugoid frequency vs the refined approximation (1 %) with Lanchester 5–15 % high;
    phugoid damping (20 %) and > 2.5 times the constant-thrust value; roll subsidence
    vs L_p (3 %); Dutch roll (15 % / 20 %); spiral unstable as the criterion says,
    every other mode stable. Simulated phugoid period (1 %) and damping (3 %);
    simulated spiral growth rate (5 %).
  - fixed-wing autopilot (20): roll and pitch use the whole surface at the
    saturation error, with the right signs; outer loops slower by the separations;
    faster flight gives faster inner loops; `wrap_angle`; rejects invalid input;
    commands start at the trim. Closed loop: holds the trim and cures the spiral
    (10° of bank); course step 90° (settled within 0.5° by 15 s, altitude ±1 m);
    altitude step +20 m (overshoot < 3 m); airspeed steps to 20 and 30 m/s; fast
    descending reversal does not dive (regression); crosswind flown with the crab
    angle asin(5/25); reset repeats the flight. Orbit guidance: tangent on the circle
    (both directions), at the centre from far away, away from it inside; rejects
    invalid input; the autopilot holds a 150 m orbit (±0.5 m, bank atan(V²/gR) ±1°).
  - indoor geometry (58): the overhang formula written out equal to NumPy's
    reductions bit for bit (2 and 3 components, 100 000 rows, one point at a
    time); box distances by hand (8 points: centre, face, past a
    face, edge and corner, inside); the box moves with its centre; yaw 90° turns
    its length to East, yaw 45° gives a diamond, yaw 30° shows the sense of the
    turn; turning shape and point together changes nothing (50 random, seeded);
    cylinder distances by hand (7 points); room clearance by hand (8 points) and
    `contains`; wall clearance by hand (9 points: the floor left out, below the
    floor, above the ceiling, 3-4-5 corners); it is never less than the clearance
    and equal in the upper half; rejects invalid input; read-only; for every shape
    (the room with and without its floor), many points at
    once equal one by one, the distance never changes faster than the point moves
    (1000 random pairs), and outside the convex ones the gradient has length 1.
  - ground contact (27): the Iris gear's corners and sizes (k = 3727 N/m, ζ = 0.5);
    rejects invalid gear (7 cases); read-only; no force above or on the floor;
    normal force = spring + damper and never pulls; friction against the slide,
    below μN (4 speeds); forces in body axes and their moment exact with the Iris
    banked 10°; a spinning Iris on a 30° heading braked by its four feet (exact
    moment); at rest it sinks mg/(4k) and is an equilibrium (1e-12); put down
    touching, it settles at 100 Hz (1e-6); every mode at rest stable with RK4 at
    100 Hz, ζ = 0.7 or v_s = 0.1 m/s unstable; the profile carries its gear; a drop
    matches the exact bounce (rebound 0.2 %, time below the floor 0.3 ms) with a
    restitution above the textbook one; a slide reaches 1 m/s in the closed-form time
    (1 %); a rough landing (0.5 m, banked, sliding, spinning) ends at rest and level.
  - take-off and landing (18): land detection rejects invalid settings (4 cases);
    every gain set has one; on the ground (holding, pushing down, climbing too
    slowly) the motors are stopped, the integrators zero and the state exactly at
    rest; waiting 1 s or 5 s before a take-off gives the same flight bit for bit;
    the take-off matches the same climb in the air (0.02 m/s after 0.3 s, 0.005 after
    1 s), straight up, never below the resting height; a 0.5 m/s landing touches at
    2 s, does not bounce, is detected within 2 s and ends at rest, motors stopped; a
    take-off after a landing (same autopilot) equals a fresh one (1e-6); an
    autopilot told it is flying finds the floor when asked to descend, and really
    hovers when asked to hold; no landing in the air (hover, cruise and brake, drop
    and stop, a 5 m/s descent); take off, land and take off again.
  - hitbox (34): the reach of a hitbox (phase 16); the reach of a disc by hand (3-4-5, 1.25 m where |c| + r gives
    1.40, and with a thickness) and against its edges sampled every 0.5° (3 discs,
    3 thicknesses); box corners; the bounding sphere takes the farthest of rotors
    and body; rotor spheres hold their cylinders exactly (3-4-5); box spheres cover
    the box (4 grids, sampled) and reach by hand; union and extent; the Iris's 13
    spheres hold its rotor cylinders and its whole collision box, their radii and
    reach up, down, forward and sideways by hand (0.275 m high); the bounding
    sphere (0.3844 m) holds everything; the 13 spheres reach at most max(|c| + r)
    (0.2 mm past the bounding sphere) and give back 0.233 / 0.104 / 0.036 m up,
    forward and sideways; the profile carries them; rejects invalid input (8
    cases); read-only.
  - collisions (40), with the bounding sphere unless said: hops of the gear of
    0.2 mm and 9.9 mm are not take-offs, one of 10.1 mm and back is a floor crash
    (reference and batch monitors); straight at the north
    wall, the ceiling, a crate and a pillar, the moment exact (1e-9) and the
    obstacle named by its index; a sphere ahead of
    the nose on a 90° heading; the earliest of two contacts in one step wins; a
    start inside a wall is reported at the first sample; the floor margin is the
    lowest foot nose up 20° on five headings (1e-12); a free fall onto the floor
    within g dt²/(8v) of the exact moment; standing 3 s and taking off to a hover
    are not crashes, coming back down is; reset; rejects invalid input (4 cases);
    tunnelling: a 2 cm slab seen at every phase with steps 1 % below 2R + w and
    jumped 1 % above it; grazing a 5 cm pillar at 20 m/s misses at most
    ρ − sqrt(ρ² − s²/4) (found within 5 %). The Iris's 13 spheres: climbing to the
    ceiling they touch 0.233 m higher than the sphere, rolled 90° 0.197 m sooner
    than level (exact moments); nose first into a wall at 0.280 m; take-off and
    hover are no crash; a thin wall head on needs 58 m/s; a graze at 20 m/s is
    missed up to 3.1 cm by the samples alone, deeper than with the sphere. The
    swept check: the thin wall jumped by the samples found at every phase at the
    exact moment; pillar grazes from 2 µm deep found within 2e-5 s of the first
    touch; passing 10 µm or 1 mm away is no contact, within 1 µm is; a graze
    between samples beats a contact at the sample; the move is the chord; far from
    everything nothing is advanced; the Iris's 13 spheres' grazes found.
  - gates (41): rectangular frame distances by hand (7 points) and equal to its four
    bars (3000 random, seeded); torus distances by hand (5 points) and against its
    centre circle by brute force; the yaw is a heading (30°); many points at once,
    1-Lipschitz and gradient of length 1 outside the frame (both shapes); straight
    crossings forward and backward with exact fractions, a slanted one, six moves
    that do not go through, edges inside, the opening judged where the plane is cut;
    one crossing in a sampled flight at the exact moment (1e-12); a frame hit
    reported as a gate; rejects invalid input (6 cases); read-only.
  - referee (8): three gates in order (pass moments and lap time 1e-9); a later gate
    first does not count (timeout); a gate crossed backwards does not count and is
    then flown forward; a crash ends the lap (exact moment); a finish 2 ms before a
    crash in the same step is a finish, a crash 2 ms before the last gate is a
    crash; reset repeats a crashed lap; rejects invalid input.
  - course files (34): the first course loads (types, headings in radians); the
    format in the docstring is a valid course; optional parts; 19 mistakes in the
    format and 7 in the layout name their place (the z-down hint for a gate below
    the floor); a broken file and a typo name the file; the Iris rests at 0.054 m;
    the start state; the course builds its monitor and referee; a straight lap of a
    course finishes at the exact moment (1e-9).
  - course flight (3): the Iris finishes the first course at 3 m/s through the four
    gates in order without a contact (lap 8.81 ± 0.02 s); it starts on its gear,
    takes off and stays inside the room; every crossing is on the gate's plane and
    in its opening.
  - vector (22): `cross` bit for bit equal to `np.cross` (single pairs, stacks,
    broadcasting, components over 16 orders of magnitude), basis vectors,
    perpendicular to both, wrong shapes rejected; `matvec` equal to `@` to rounding
    on five shape combinations, its terms added in order, rows independent of the
    batch, wrong shapes rejected.
  - batch rigid body (12): quaternion matrices, derivatives (bit for bit) and
    normalisation against the reference; every body's derivative (1e-12) and 2 s
    of RK4 flight (1e-12) against `RigidBody`; a body alone or among 1000 bit for
    bit; free fall of tumbling bodies; one time per drone; invalid input.
  - batch multirotor (11): the floor contact against the reference on two floor
    heights; no force in the air; every drone's derivative against `Multirotor`
    (with and without contact, with a changing density and wind; 1e-12); alone or
    in a batch bit for bit; resting on the gear is at rest; commands start at zero;
    the 882 rotor commands of the reference lap replayed within 1e-9.
  - batch rate control (11): the mixer's inverse with both clips; 300 updates of
    50 drones against `RateController`; alone or in a batch bit for bit; 3 s of
    closed-loop flight of 12 drones within 1e-9; the exact discrete first order of
    the P-only loop; reset of chosen drones; invalid input.
  - batch autopilot (14): a feed-forward is a velocity error of a / kp;
    PX4's anti-windup (phase 16); quaternion product, conjugate, rotation vector and
    `from_matrix` (every branch) against the reference; the attitude loop and 200
    updates of the velocity loop against the reference; four drones taking off at
    different moments, climbing, turning, descending and landing within 1e-9 of
    their reference flights and landed at the same steps; alone or in a batch;
    drones on the ground keep their loops at zero; a drone declared landed in the
    air takes off from clean loops; reset keeps `landed`; the first course flown
    by three drones within 1e-9 of the reference lap.
  - batch referee (12): 95 sampled flights (every kind of contact, grazes between
    samples, drones standing on the floor) against the reference monitor; margins;
    alone or in a batch; chosen drones checked and reset; laps (the reference lap,
    moved, backwards, random flights; two time limits) against the reference
    referee; forward crossings of both gate types; events in the same step and a
    crashed drone reset; a drone on its own clock; ended laps not judged again;
    invalid input.
  - batch flight (5): four speeds in one batch against the reference engine
    (states 1e-9, end, passes); a reset drone repeats its lap bit for bit and
    disturbs nobody; each lap's end reported once; `fly_laps`; invalid input.
  - Kalman filter (20): the running mean and σ²/k exactly; the steady-state gains of
    Kalata's alpha-beta filter; the lag behind a constant acceleration (a T²/β and
    its two companions); two updates one after the other equal one stacked update
    (information adds up); the continuous noise does not depend on how an interval
    is split, the piecewise one does; NEES inside its χ² interval over 300 seeded
    runs, and far outside it for an overconfident filter.
  - rate pilot (13): on the floor turning charges nothing (the rate loop alone
    charges its limits); take-off at the first step above the weight, not at
    exactly the weight; a take-off after waiting is a fresh pilot's bit for bit;
    in the air it is `RateController` bit for bit; declared landed it starts from
    a clean loop; it never lands by itself; the batch against the reference (8
    drones, 1e-9, landed at the same steps), alone or in a batch, reset per
    drone, landed integrals zero after every call, in the batch loop at 90 % of
    the weight no crash.
  - spaces (30): `BoxSpace` (limits, contains, seeded samples, read-only, bad
    limits); actions by hand, clipped, inverse, the Iris envelope; opening points
    by hand (rectangle, turned 30°, circle) and on the edge in order; the
    observation by hand nose North and East, the attitude matrix, 200 random
    attitudes rotated back, the last gate repeated, many drones bit for bit.
  - reward (13): a straight lap by hand (0.1 m every step, 14 m, three bonuses);
    backwards through a gate; a crash paid once; weights; the first course's lap
    adds up gate by gate; drones not flying get nothing; many drones; the time
    term (dt per step while the lap goes on); episode end; bad weights.
  - environment (14): reset and step shapes and types; least thrust stands and is
    truncated; three episodes against the reference engine (states 1e-9,
    rewards, end, final observation); alone or among four with restarts; a
    restarted drone as a fresh environment, landed, clean loop; time limit;
    seeds; action repeat; previous action clipped; bad input.
  - baseline (15): the path by hand, points along it, the closest point only a
    few segments ahead; the speed plan by hand; straight up first, progress never
    back (also when pushed back); the best lap (6.773 +- 0.02 s, > 5 cm clear);
    against the reference engine (1e-9); different settings as alone; through
    the environment's actions at 50 Hz (finishes) and at 100 Hz (the return gate
    by gate, 1e-9); the sweep keeps the robust setting and fails loudly; bad
    paths and settings.
  - Gymnasium adapter (6, skipped without Gymnasium): `check_env` passes;
    spaces; one and n drones bit for bit as `CourseEnv` (final observations
    included); the same as Gymnasium's `SyncVectorEnv` over copies; a finished
    lap's time in the info.
  - network (12): the forward pass by hand; gradients against central
    differences (3 shapes); orthogonal initial weights; a row alone or in a
    batch to 1e-13; Adam by hand; sin(x) learned; clipping; save and load bit
    for bit; bad input.
  - policy (8): log-probability and entropy against `scipy.stats`; their
    gradients; samples with the policy's mean and spread; a new policy near
    zero; the normaliser in pieces equal to all the data at once; clipping and
    a constant input; the agent acts with the mean and is saved bit for bit;
    bad input.
  - PPO (11): the experience of a scripted environment completed as each step
    ended; GAE by hand, with lambda 1 (Monte Carlo) and 0 (one step), cut at an
    end; a continuous bandit; the double integrator's LQR gain within 5 %
    (measured 1.6 %); the same seed the same training; the learning-rate
    schedule and diagnostics; a short training on the first course; bad
    settings.
  - training (10): the baseline through `fly` (lap, clearance, states recorded
    to where the lap ended); laps that time out and crash; an evaluation
    repeated; which evaluation is better (the margin first); a short training's
    log and agents, repeated by its seed; the margin turns the closest pass into
    a crash; a set of courses evaluated; a short training on random courses; a
    second stage counts the first's steps; the saved policy (3.235 +- 0.05 s,
    > 5 cm, the same lap in the reference engine).
  - courses and surroundings (11): closest points by hand (box face, edge and
    corner; column; torus); the room's faces and the nearest first, in body
    axes (nose North and East); an obstacle among the surfaces; the
    observation with surroundings (the old part unchanged, many drones bit for
    bit); 200 random courses keep their promises (ranges, spacing, the path's
    clearance from obstacles and walls); a seed repeats a course; a cautious
    baseline finishes six random courses; many courses fly as their own
    environments until renewed, then truncated with their last observation;
    seeds repeat; bad input.
  - parallel (6): worker seeds; two workers fly as one environment with all
    the drones (bit for bit, restarts included); random courses in workers as
    in one process; errors in a worker reach the main process; bad input; a
    training is the same with one worker and with two.
  - motors (13): the Iris's time constants; the derivative by hand; the exact
    discrete and the continuous response, up and down; hover an equilibrium;
    the forces from the state's speeds; without the lag as before; the batch
    against the reference (300 drones) and an episode against the reference
    engine; the rate loop stays stable; the phase 11 policy with the lag; bad
    input.
  - ground effect (10): the factor by hand; the height where fixed rotor speeds
    hold the Iris; moving fast matters less; a tilted drone levelled; the batch
    against the reference (with and without the lag); stopped rotors as
    without it; an episode against the reference engine; the phase 11 policy;
    bad input.
  - estimator (11): the specific force by hand; rotation vectors to
    quaternions; perfect sensors give the true state (and close with the
    delay); frames exactly `delay` late; the lab's spreads against the filter's
    theory (and the optimal gain); the lab along the policy's lap; biases;
    restarts; seeds; bad input.
  - latency and sensing (11): the latency against the reference engine with
    delayed commands (30 ms, 20 ms with the lag); restarts clear the commands on
    their way; perfect sensors see the true state; the observation from the
    estimate; the phase 11 policy with each effect; the switches.
  - randomisation (11): every drawn drone the reference with its numbers; the
    profile's numbers one by one change nothing; alone or in a batch; draws in
    their ranges and repeated; no randomisation is the environment of before; a
    drawn drone's episode against the reference engine (two seeds); a restart
    draws only that drone; each drone's latency; bad numbers; the phase 11
    policy on drawn drones.
  - stop after the finish (8): when a drone is stopped; a drone that stops
    (lap time, rewards, flag); one that runs out of time; one that crashes
    after the finish (against the reference engine); restarts beside another
    drone; the observation's size; the phase 11 policy does not stop; the
    overrun costs the length flown.
  - training with realism (5): a widened agent acts as before; the realism's
    label; the evaluation on drawn drones; a short training in the randomised
    lab with the stop; the baseline through the interface.
  - recordings (11): a course written as a file's contents and read back
    (first course, as YAML, 30 random courses); the phase 11 lap recorded
    whole (times, states, gate passes between the samples through each gate's
    plane); a climb recorded where it touched the ceiling; every drone of a
    batch to its own end; laps from a flight; a recording written and read
    back (rounding, strict JSON, size); written whole or not at all; only
    finished files listed; a broken file names itself; bad input.
  - recording trainings (8): one recording and agent per evaluation, as the
    log says, the agent flying its lap again; the same training without
    recording; drawn drones as evaluated; one lap per course; random courses'
    validation laps; plain JSON info; an agent flown again and recorded; the
    realism from an agent's label.
  - viewer's shapes and run (18): boxes, columns, rectangular frames and tori
    on the collision surfaces with faces outwards (frames reaching their
    corners, the opening clear); the room's edges and grid; the first course;
    merging meshes; the drone's rotors; a sphere; the overview camera; a run
    read as it grows; a broken file; a row being written; a second stage from
    an earlier agent; two stages.
  - viewer's server and start (12): faces into triangles and lines into
    segments; course and drone ids; the page's files and their kinds, nothing
    outside its folder; only the kinds of file the page uses, the correct
    opening address, a run sent as it grows; what a summary holds; a course and
    a drone for the page; bad requests; one file and a folder not there yet;
    the browser or the window, and the server stopped; a window that cannot
    open; the playback in JavaScript (with node, skipped without it).
  - the page's playback (20, `tests/web/playback.test.mjs`, node): slerp; a
    pose between samples; the samples behind the drone; three.js places the
    body in NED as the simulator does; order and the pause; the pause in wall
    time; nothing moves before the samples arrive; new recordings; the run's
    order changing; the keys; one course at a time; where every drone is;
    trails fading; trails of the earlier first laps; trails of the same course
    only; what the recordings say about learning; the page reads every summary
    again when the order changed; a preview (phase 15); phase 17 (20): the
    endings after the finish in the laps, the words and the trails; the
    preview's line about the teacher's path.
  - PX4's thrust (19, `test_px4_thrust.py`): PX4's unit tests'
    effectiveness (quadrotor X,
    hexarotor X); the Iris's against its allocation; the square X's mix by
    hand; no coupling, roll and pitch scaled alike; a torque keeps the
    collective; 28.27 N and hover 0.527; the envelope 10-90 %; the motor
    model at four factors; Jineta's rotor is factor 1.
  - observation outside the environment (5): one drone's row is the
    environment's bit for bit (ideal, sensors, finish flag, nearest
    surfaces); agents that do not fit refused.
  - pilot (13): the reference engine through the pilot flies the
    environment's lap (and with the stop); the envelope and PX4's thrust;
    acting every 0.02 s with jittered samples; a wall, the floor, the time
    limit, upside down, silence, an old sample; the closest approach as
    `fly`; a recorded lap; bad settings.
  - MAVLink (13, skipped without pymavlink): a sending connection bound and
    receiving first, a reset skipped, resets without end (Windows); PX4's
    mode numbers; ODOMETRY
    (NED, body-axis velocity, refused frames and NaN); a whole lap through a
    scripted PX4 (the order of the start, every command on the wire with
    its sample's time, Hold); a crash kills; silence lands; PX4 leaving
    offboard gets nothing; no PX4.
  - stand-in (19, skipped without pymavlink): phase 11's lap through the
    network as in training (2e-7 s); with the motor lag; a crash; free fall
    at g; silence lands; offboard rules; ODOMETRY rates; arming on the
    ground; aligned from another frame; the spool-up wait; `python -m
    riendas` on the wall clock; PX4's loop (the environment's crash); a
    latency in all over three networks (the environment's 20 ms), commands
    later than it, each setpoint due by its own sample (phase 15); the
    estimate reported; the command line's lab.
  - SIH and PX4's parameters (9): SIH's numbers by hand; SIH's forces as the
    Iris's; PX4's allocation from the parameters; every parameter in PX4
    with its type; integers bytewise; set and confirmed by the stand-in; one
    not known.
  - frame (7): heading of a tilted attitude (4); the start on the course's
    start; a turn and a shift; tilt kept.
  - rate-loop steps (6, skipped without pymavlink): metrics in closed form
    (first order with dead time, second order), never reaching, only after
    the step, between samples; Jineta's loop through the stand-in.
  - PX4's rate loop (60): the gyro filters against closed forms (DC, -3 dB
    at the cutoff, Nyquist, no peak, off out of range; a first-order step; a
    ramp differentiated; reset); the PID by hand (P x K; the integral's
    growth, factor and clamp; landed; saturation in each direction; the D
    term; the yaw filter); parameters checked and scaled; PX4's desaturation
    unit tests (27 cases, the named ones); weak rotors; unallocated torque
    and flags; a saturating cycle flags the next; PX4's log (parameters,
    filters, torque and integral, motors); the closed loop on the Iris (hover
    held; SITL's step; 100 Hz as 250 Hz; Jineta's twice as fast; K; yaw);
    the pilot's signals, take-off and gyro noise.
  - PX4's loop for many drones (9): the allocation exactly the reference's;
    weak rotors; 200 cycles within 1e-12 with K per drone; 3 s of flight
    within 1e-9; resets; each drone's maximum speed; gyro noise; bad input.
  - the environment over PX4's loop (8): episodes against the reference
    engine (2); Jineta's loop the default; phase 11's policy over each loop;
    the gyro's noise and generator; K per drawn drone, log-uniform; no K
    over Jineta's loop; the labels.
  - sensitivity and narrowed ranges (6): the drones read are the
    environment's (both loops); the thirds; no draws refused; the ranges and
    their thrust-to-weight; the labels of the ranges.
  - the policy over PX4's loop (2): the course over PX4's loop and its lab,
    not over Jineta's; more than 15 % of 64 drawn drones.
  - drone files (45, phase 15): `gains.position` read, written, PX4's left
    out (phase 16); the Iris's file is the code's Iris; written
    back through JSON and YAML; flu and frd; another origin than the centre
    of mass; the defaults and their sources; PX4's names; presets of
    ranges; the gear's springs by hand; the hitbox; 31 mistakes and their
    places; a file's name, bad YAML.
  - a real drone's PX4 (27): QGroundControl's and an airframe's files;
    broken files; the rate loop and its defaults; 6 features refused; the
    Iris's allocation at any scale, another frame (6), a square not the
    Iris; the notes; a drone file's PX4 file; SIH's 61 parameters.
  - the X500 (7): mass and inertia by hand; rotors and motor model; its
    collision boxes in its hitbox; its skids; PX4's two airframes; its rate
    loop; a take-off and hover.
  - course checks (20): the samples of a frame and of a way; the first and
    random courses; frames on obstacles and on each other; things in a
    way (a box on the safe side, a thin pole, a wall, a gate); the
    generator's last call; the Iris's fit by hand; a drone that does not
    fit, its start's heading and frames; the environment's margin; every
    problem told, a draft with no gates, a course written as a file (4, phase
    21).
  - worlds (20): realisms and worlds through JSON; in an agent's file; old
    agents by their label; a realism for a drone; a training of the X500
    and its recordings, laps and world; random courses with a drone;
    `record_agent`, `sensitivity`, `riendas` and the stand-in in an agent's
    world (its path within 2.4e-7 m).
  - the builder (11): the Iris and the X500 described by hand; a course
    alone; mistakes; a drone that does not fit; a margin's warning; a PX4
    file's notes; files of neither kind; templates.
  - the viewer's preview (5): the drone standing (phase 17: with the
    teacher's path's line); only `standing` added; served; the command
    line; files that cannot be read.
  - imitation (13, phase 15b and 16): the fit of a known function; its
    refusals; `imitate` with the slow path follower (16 of 16 it never
    saw, 8.4-8.9 s); the automatic teacher's copy with and without the
    stop; the refusals; the starting agent and the last update judged; the
    normaliser fixed or not; the command line's refusals and `--teacher`'s
    wiring.
  - the automatic teacher's path (15, phase 16): a straight path; half a
    circle; the curvature as the tangent's turn; refusals; the first
    course with both drones; the stop run by hand; a slanted gate; a
    column beside the way; two columns in order; the gaps every spacing;
    refusals by name; 12 random courses with each drone.
  - its schedule (12, phase 16): see phase 16, step 2.
  - the teacher (11, phase 16): see phase 16, step 3.
  - its survey (8, phase 16 and 17): two courses flown by two workers, their
    rows the same as one flown alone, their laps (teacher and copy, with the
    planned path) and the copy in its world; PPO's stage after them; the
    summary; refusals (5).
  - how a lap ended after the finish (9, phase 17): the environment's
    `crossed` and `crossing_time` for a finish, a crash and a time-out after
    it, and a stop; a lap held on the floor; `fly`'s gates and last gate's
    time, also when the lap ends in the step that crossed it; `endings` and
    its words by hand; a drawn evaluation; the training's log and the
    viewer's share; a log from before; recordings and the viewer's
    summaries.
  - the planned path (5, phase 17): drawn evenly along the whole path; the
    teacher's schedule is the preview's; a recording keeps its paths (and a
    file without them reads as before; refusals); a training keeps the
    path in every recording; a preview's path and time, or the refusal.
  - `taller train` (9, phase 17): the workers; the default folder; a run
    from two files (its stages, paths, the policy's world and numbers); what
    is not trained is said; the command line's refusals (4) and wiring.
  - the film (7, phase 17): the ease; the camera between keys; an orbit;
    shots and their pictures; cards; the demo's cameras; a short film of a
    preview in a real browser (skipped without Playwright).
  - the models (12, phase 18). Sources, licences, hubs, propellers, feet,
    size, choice by shape, the .glb reader and the server.
  - the compiled page (11, phase 18). Its source hashes, pinned packages,
    build and server. In Chromium, the course and camera, 64 drones, the
    keys and charts, preview and fallback shapes, the two addresses with
    browser history and a live run, and the frame clock of the film.
  - the hover thrust seen (17, phase 20): a drawn drone given it neither climbs
    nor sinks; the X500's by hand; its error; an agent's world; the five
    policies of before, that do not see it.
  - the family of schedules (13, phase 20), the teacher of each drone's pace (8)
    and its training and thirds (11): see phase 20, steps 2, 3, 4 and 7.
  - the hover (22, phase 20): PX4's filter against its own C++
    (`tests/data/px4_hover_thrust_filter.npz`); the balance; through the
    stand-in; refusals.
  - the report of the phase's measure (4, phase 20); the two policies kept, each
    drone at its pace (2).
  - the course editor (9, phase 21): its questions against the checks, the planner
    and the files; a flight that does not hold the window; the solids drawn on the
    collision model's surfaces; a course built with the mouse in a real browser.
  - the hangar (phase 22): solids (18), battery (8), powertrain (34),
    PX4's gains (35), catalogue, assembly and drone file, with a lap of every
    size (69), its questions and its screen (13).
  - how a drone looks (phase 22b): its numbers those of phase 22, whatever a part
    looks like; drawn where it is weighed; looks read strictly; its parts through
    files, worlds and recordings; the shapes (29 with one in the viewer: sixteen
    drones from their parts).
- Examples (all run, `python -m examples.<name>`):
  - `projectile_drag.py` — vacuum vs drag.
  - `density_comparison.py` — constant vs exponential vs ISA density (~1.7 km apogee:
    ISA and exponential agree within ~1 %).
  - `density_comparison_2.py` — low-drag shot to ~15 km plus log-scale density
    profiles; the ISA bends at the tropopause.
  - `dzhanibekov.py` — intermediate-axis instability.
  - `tumbling_projectile.py` — tumbling body in vacuum, centre of mass on the exact
    parabola (deviation ~1e-11 m).
  - `wind_comparison.py` — body dropped from 500 m: still air vs uniform wind vs
    veering shear profile (ground tracks).
  - `wind_gust.py` — power-law mean wind + 1-cosine gust: the body lags the wind.
  - `iris_velocity_step.py` — Iris under the autopilot: 10 m/s North, then stop
    (speed, pitch, rotor speeds, altitude), plus the top speed (20.7 m/s at 45°).
  - `iris_course.py` — the Iris flies the first course through the gate centres at
    3 m/s (lap 8.81 s): the course from above and from the side, path coloured by
    speed, crossings marked. `fly_course(course, speed)` is reused by tests.
  - `benchmark.py` — times a lap of the first course in the reference engine
    (best of several runs), `--profile` shows where the time goes.
  - `batch_course.py` — five Iris at 2 to 4 m/s fly two laps each in one batch
    (the 3.5 and 4 m/s ones clip a gate), and the batch's speed against n.
    `GateGuidance`, `course_flight` and `fly_laps` are reused by tests.
  - `env_random.py` — the environment with random actions (64 drones: every
    episode a crash after ~0.8 s) and its speed against n.
  - `baseline_course.py` — the baseline's sweep on the first course (time to
    beat 6.77 s) and the best lap drawn with the planned path.
  - `train_course.py` — trains the Iris on the first course in two stages
    (without and with the 5 cm margin) and measures it against the baseline.
  - `policy_course.py` — flies a trained policy (by default
    `policies/first_course.npz`; with its stop if it was trained with one;
    `--lab` in the lab) and draws its lap with the baseline's.
  - `train_random.py` — trains on random courses and compares the policy with
    the baseline swept on 20 test courses (`--compare` for an agent;
    `--workers`).
  - `parallel_speed.py` — the environment's speed with 1, 2, 4, 8 workers.
  - `thrust_report.py` — two policies on the same drawn drones, one that sees
    the hover thrust and one that does not, and what it does told a wrong one
    (phase 20).
  - `realism_policy.py` — a policy (by default phase 11's) flown with each
    effect of phase 12 and all of them, and over PX4's rate loop.
  - `train_realism.py` — trains in the randomised lab, with the stop after the
    finish (or `--no-stop`), from scratch or from an agent (`--start`), and
    measures it on drawn drones against the phase 11 policy and the baseline;
    `--px4-loop` over PX4's rate loop and the narrowed ranges, `--warmup`
    steps over PX4's loop alone first (phase 14b); `--teacher` starts from
    a copy of the automatic teacher and measures the teacher beside the
    agent (phase 16; `TEACHER_PPO`, `TEACHER_EXPLORATION`; phase 15b's
    `--imitate-baseline` removed).
  - `teacher_survey.py` — the automatic teacher on the first course and
    random ones, the Iris and the X500: the teacher, its copy, PPO
    (`--train`), a CSV and a summary (phase 16); phase 17: `--workers`
    courses at a time, their laps (`--laps`, 8) in `<drone>_<course>/`
    (`1_teacher`, `2_copy`, `3_ppo`, `copy.npz`), the crashes after the
    finish in the CSV, PPO through `teacher.learn`.
  - `demo.py` — the demo video (phase 17): the X500's and the Iris's
    policies of `policies/` measured and filmed (`tribuna.film`), with
    cards; `--quick`, `--browser`, `--out` (`docs/demo`).
  - `sensitivity.py` — which drawn drones a policy (or `--baseline`) fails:
    the share that finishes in each third of every drawn number (phase 14b;
    `--px4-loop`, `--drones`, `--seed`; phase 15: the agent's own lab,
    course and drone, `--course`, `--drone`).
  - `record_agent.py` — flies a saved agent again (as an evaluation does) and
    records it for the viewer (`runs/replays/<agent>`), in its world
    (`--course`, `--drone`, `--realism`).
  - Phase 15: `train_course`, `train_random` and `train_realism` take
    `--drone` (and `--course` but `train_random`); `policy_course` flies an
    agent's nominal world (`--lab`, `--ideal`, `--course`).
  - The training examples record by default (`--no-record`) and print the
    command to watch them: `python -m tribuna <out>` (the viewer, phase 13).
- Physics note (intermediate-axis instability, torque-free): spin Ω about the
  intermediate axis grows any tiny perturbation at rate
  `λ = Ω·sqrt((I2−I1)(I3−I2)/(I1·I3))`. The example perturbation (0.01 rad/s on p
  and r) is an arbitrary stand-in for real imperfections, not a physical constant.
  The flip time grows only with the logarithm of the perturbation size
  (~ln(10)/λ ≈ 2 s per 10× smaller for I = diag(1,2,3), Ω = 2); it shrinks with
  faster spin and larger λ. Exactly zero perturbation never flips. Spin about the
  smallest or largest axis is stable.
- Still open, on purpose (each has its moment):
  1. After `stop` fires, the last sample overshoots the event (e.g. ~v·dt below
     the floor). The events that matter give their moment interpolated inside the
     step (collisions, gate crossings, the lap time); the state at that moment is
     not stored (the run keeps samples only).
  2. The ISA functions are scalar-only (`if` on the altitude, `math`), so the batch
     engine cannot use them (it calls environment models with arrays). Indoors the
     density is constant over the height of a room; vectorise them (`np.where`)
     only if a batch ever flies outdoors.
  3. `RotatingBody` and `RigidBody` still duplicate Euler's equations (inertia
     validation is already shared). Revisit when a vehicle needs attitude-only runs.
  4. Mixer saturation is plain clipping. It already happens for an instant at every
     velocity step (one rotor at 0, another at the maximum). A smarter strategy
     (give up yaw before roll and pitch, as PX4 does) when it starts to matter —
     an aggressive racing policy will saturate often (phase 11).
  5. (Closed in phase 12, step 2: `Multirotor(..., motor_lag=True)`, the rotor
     speeds in the state.)
  6. Body drag is the weakest number: generic PX4 ballistic coefficient, and a
     placeholder for the vertical axis. The resulting top speed (20.7 m/s at 45°)
     is plausible but not validated against any Iris measurement.
  7. Rotor effects left out: axial-inflow thrust loss, rolling moment, gyroscopic
     moments; rotor inertia (1–3 %) left out of the Iris inertia. (The ground
     effect came in phase 12, step 3; the ceiling effect is loose end 44.)
  8. (Closed in phase 10: the policy acts at 50 Hz, `action_repeat` = 2 over the
     100 Hz rate loop.)
  9. An agile multirotor profile (thrust-to-weight around 5–10, as data with open
     sources): the Iris (1.9) is enough to start, not to race. (Phase 15: a
     drone file can hold one; the X500, the second drone, is slower: 1.69.)
  10. No position loop in the autopilot: the velocity loop holds vertical speed,
      not altitude (the Iris climbs ~0.6 m during a 10 m/s cruise). The phase 10
      baseline closes it outside, by pure pursuit of its path; a vehicle asked to
      hold a point still needs one.
  11. The attitude loop treats the whole rotation vector with per-axis gains; PX4
      gives the tilt priority over yaw ("reduced attitude", `MC_YAW_WEIGHT`). Not
      needed so far (tilt recovers in ~0.6 s with heading errors present).
  12. With the slow PX4 horizontal integral, braking leaves a small velocity tail
      while the drag compensation unwinds (a few tenths of m/s for a few seconds).
      PX4 reduces this with feedforward from its trajectory generator.
  13. The top speed of a multirotor depends on the flight path (in a climb the
      velocity loop gives more thrust, and the same tilt more horizontal force), so
      it is a function of the manoeuvre, not one number. 20.7 m/s is level flight
      only.
  14. Walls, ceiling and obstacles are detected but exert no force: a collision
      ends the run (`CollisionMonitor` as `stop`). If a later task needs to bounce
      off a wall, it needs a contact model like the floor's.
  15. The source's stall gives C_L_max ≈ 2.2 near α ≈ 22° (C_L_alpha = 5.61 and
      α₀ = 27°), high for a small UAV (typically 1.2–1.5). Irrelevant while the
      aircraft flies at α < 10°; revisit if it has to manoeuvre hard.
  16. The side force and the lateral moments use β in body axes, and drag has no
      side component: the small-β simplification of the source.
  17. Control-surface limits live only in the autopilot (±30°): the vehicle model
      accepts any deflection, and the trim at low speed asks for more (−22° of
      elevator at 18 m/s, −35° at 15 m/s). Move the limits into the vehicle when a
      second controller (or a policy) could exceed them.
  18. F_y differs from the source's case 3 by 0.0015 N (3e-5) with every input it
      depends on matching to 1e-9. Not explained; the test tolerates it with a
      comment.
  19. The fixed-wing autopilot gains are designed at one trim (the operating speed)
      and not rescheduled with speed. Tested from 18 to 30 m/s.
  20. The course loop uses the airspeed in its gains (Beard & McLain use the ground
      speed): equal in still air, different in a strong wind.
  21. (Phase 12, step 1: training can be split over processes,
      `ParallelEnv`; its speed on the author's computer is to be measured.)
      Speed (one core, the first course, author's computer, end of phase 10): the
      batch engine at 1 024 drones does 58 093 drone-steps/s (~580× real time),
      the environment 32 475 steps/s (~650×; table in the phase 10 decision log).
      Swift trained at over 700×. Training (phase 11, Claude's workspace, two
      runs on two cores): ~10 500 environment steps/s with 256 drones on one
      course (20 M steps in 32 minutes), ~5 000 on two random courses of 128 with
      the surroundings. Next gains: several processes (one batch per core), a
      course per drone (loose end 30); compiled code (Numba) or a GPU only if
      that is not enough.
  22. Stochastic turbulence (Dryden/von Kármán) is not modelled; indoors it only
      matters as the drone's own wash off walls and floor, which is beyond this
      model.
  23. Floor contact at 100 Hz is stable but coarse for hard impacts (a bounce lasts
      ~5 steps; −1.9 % in rebound height), and friction is soft below 0.2 m/s (a
      foot creeps under a slow sideways push). Both come from the step: sub-steps
      for the contact, or an implicit friction, if a task needs better.
  24. Only multirotors have a landing gear; the fixed wing has no contact model.
  25. The floor is judged by the landing gear only: a drone banked hard or upside
      down close to the floor touches it with a rotor first, and the crash is seen
      only when a foot (or its centre of mass) gets there.
  26. (Closed in phase 9, step 6: the swept check.) What is left: the move
      between samples is a straight line, so a graze shallower than the gap between
      the true curved path and its chord (~ a dt²/8, 0.25 mm at 20 m/s² and 100 Hz)
      can still be missed, and a near miss within ~10 µm can take the advancement
      a few thousand iterations (measured: ~2 000 at 2 µm, ~100 at 1 mm).
  27. The hitbox spheres hold the PX4 collision geometry, which is itself a coarse
      envelope (a 0.47 x 0.47 x 0.11 m box for arms, body and legs). A real drone's
      shape, measured, comes with its profile (phase 14). (Phase 15: a drone
      file builds its hitbox from boxes, rotor discs and spheres, the X500's
      from its model's collision boxes; boxes are upright, so a tilted part
      is held by its bounding box.)
  28. (Closed in phase 10: the baseline plans through the gates, looking ahead
      along its path; the straight-at-each-centre guidance stays as an example.)
  29. (Closed in phase 10, step 1: the overhang formula written out, the same
      numbers bit for bit, the batch a third faster on the author's computer.)
  30. (Half closed in phase 12, step 6: each drone of a batch can have its own
      numbers.) A batch has one course. Phase 11 trains on random courses with
      a batch per course (`CourseSetEnv`), which costs speed with small batches
      (decision log); a course per drone in the batch engine needs per-drone
      arrays of gates and obstacles.
  31. The batch rounds of the swept check end with the slowest drone, so a rare
      near miss of a few micrometres (a few thousand rounds, loose end 26) holds up
      its whole batch for that step.
  32. (Closed in phase 10: `RatePilot` has a landed state, and the environment
      puts a restarted drone back landed.)
  33. (Closed in phase 11, step 6: the nearest surfaces in the observation,
      `CourseEnv(nearest=4)`.)
  34. (Closed in phase 11, step 1: `picadero/gymnasium_adapter.py`, which passes
      Gymnasium's checker; the learning algorithm is the project's own.)
  35. (Closed in phase 11, step 3: a running normaliser, part of the agent.)
  36. The action envelope stays the autopilot's (decided at the start of phase
      11): the policy beat the baseline within it. Widening it (PX4's
      documentation suggests 720 deg/s for acro pilots) is for an agile profile
      (loose end 9).
  37. The baseline is a robust pure-pursuit follower, not the classical optimum;
      a minimum-time trajectory through the gates with a tracking controller
      would set a harder time to beat. The sweep's robustness test (four copies
      at 2 %, 5 cm) is a choice, and the best lap is sensitive to it.
  38. (Closed in phase 11, step 5: a time penalty of 0.25 per second, found by
      measurement; the decision log has the experiments.)
  39. (Closed in phase 12, step 7: `StopAfterFinish`, the episode goes on until
      the drone is stopped and level.) A lap ends at the last gate, so a policy
      does not care what comes after it: Claude's first policy crossed the last
      gate rolled 144° at 1.25 m, and a real drone would crash right after (the
      author's, now the repository's, crosses it tilted 18° but still turning
      fast). A real finish needs the drone under control after the last gate (an
      episode that goes on to a hover, or a penalty on the attitude at the
      finish).
  40. The policy on random courses is undertrained (step 6: 1 of 20 test
      courses after 23 M steps): it needs more experience, and more courses per
      update, than Claude's workspace gives in a session; `python -m examples.train_random` on the
      author's computer (8 courses of 128 drones) is the next measurement.
  41. (Measured in phase 12: the first course's policy does not survive the
      realism. 20 ms of latency with the motor lag, or 40 ms alone, crash it;
      10 % of the drawn drones of the randomised lab finish; it crashes after
      the finish. It stays in the repository as phase 11's result.)
  42. A training repeats only on the same computer (the network's products
      round differently elsewhere, and a training amplifies it): a policy is
      kept as a file, and its regression tests allow for rounding. Measured: the
      same recipe gave 4.325 s in Claude's workspace and 3.235 s on the author's
      computer; one training is one sample.
  43. (Closed in phase 13, step 2: a training keeps the agent of every
      recording, `out/agents/<steps>.npz`.)
  44. The ceiling effect is not modelled (phase 12, step 3: no open model with
      coefficients for a rotor of the Iris's size could be checked), nor the
      ground effect over the top of an obstacle, nor the multirotor terms of the
      ground effect (neighbouring rotors, the body). A drone flying close to a
      ceiling, or one with small propellers, would need them.
  45. (Superseded in phase 14b for a drone flown through PX4: a policy
      trained over Jineta's rate loop crashes over PX4's, so the policies to
      train are over PX4's loop, `train_realism --px4-loop --warmup`, and
      the first one is `policies/px4_course.npz`. What is left of this one:
      its agent's sensitivity, `python -m examples.sensitivity --agent
      runs/realism_course2/margin/best.npz`, the author's to run, and the
      stop below.) The policies of phase 12 are not trained yet (step 8). On the author's
      computer the first recipe (from scratch, then the stop) gave 0 % of drawn
      drones, partly by a fault of the judge, now fixed (decision log, phase
      12). Next recipe: `python -m examples.train_realism --start
      policies/first_course.npz --no-stop --refine 20e6 --workers 8 --drones
      1024 --out runs/realism_course2` (in Claude's workspace 8 M steps of it
      took the phase 11 policy from 10 % to 22 %). Run on the author's computer
      (November 2026): a first run stopped at 3.28 M steps (16 of 64 drawn
      drones at its last evaluation); a second, whole run (20 M steps in 24
      min with 8 workers, `runs/realism_course2`, which overwrote the first)
      rose from 11 of 64 to 16-18 of 64 between 3 and 11 M steps (best: 18
      of 64 at 7.2 M, `best.npz`, agent 24 903 680) and fell back to 11-13 of
      64 by 20 M (64 drones: about +-3 by chance alone). Measured by Claude
      on the 256 other drones of the training's own measure: the best agent
      23.8 % finish (3.41 s on average, closest 0.8 cm), the last 21.5 %
      (3.43 s), phase 11's 10.2 % (3.47 s). The randomised lab more than
      doubles phase 11's share, then stops: more steps will not help;
      narrower ranges (loose end 46) first. Not flown through PX4 yet.
      Through the stand-in on Windows (no latency, no sensor noise, no motor
      lag) the best agent crossed 3 gates and touched the last one, closest
      1.7 cm, as the environment predicts with no lab effects (3 gates, the
      last one touched at 3.07 s; also with the motor lag alone), while with
      the lab's nominal effects (20 ms latency, sensors) it finishes in 3.293
      s: trained only in the randomised lab, it flies best in what it was
      trained in, and the stand-in, which has no latency or sensors of its
      own, is not that. The stop on the first course
      is open: its last agent hovers before the last gate rather than cross it
      (1.5 m from the wall). To be decided with the author once the course is
      flown: train the stop from that policy, give the finish room (a longer
      room for the stop's trainings), or learn the stop on random courses.
  46. (Narrowed in phase 14b, `randomization.NARROWED`: mass and thrust
      within 5 %, the battery above 0.9, latency 5-30 ms, each a rule of the
      flights in `FIRST_FLIGHTS.md`; thrust-to-weight from 1.39 to 2.10. What
      is left: the rotor drag, which the policy over PX4's loop still fails
      at its least (7.9 % of that third against 55 % of the most) and no rule
      holds; a real drone's is to be measured; and the lowest third of the
      narrowed thrust-to-weight, 13.8 %.) The randomisation ranges are chosen, and they compound (step 6): the
      drawn thrust-to-weight ratio goes from 1.16 to 2.2 (median 1.61, the
      profile's 1.9), and the rotor drag (x 0.5-2) alone leaves the classical
      baseline 61 % of the drawn drones. Narrower ranges, or ranges measured on
      the real drone (phase 14), would make the task easier and more honest.
  47. The viewer's window (pywebview) cannot be opened in Claude's workspace
      (no desktop there): the page was run in headless Chrome (Chromium, the
      engine WebView2 is built on) and the start is tested with pywebview
      replaced; the window itself is the author's to open. Its look is the
      author's to judge.
  48. The viewer's speed is not measured on the author's computer (headless
      Chrome here draws in software, so its frame rate says nothing). Each
      frame moves the drones and their paths (64 in phase 18's test) and,
      when the recording changes, up to 10 trails. The panels read the
      engine every 125 ms.
  49. Recordings grow with the time limit: a lap ended by the time limit (30 s)
      is ~10 times a 3 s lap, so an early training whose laps wait (phase 11's
      "waiting habit") writes ~1 MB per evaluation. Not a problem at the sizes
      measured (step 6); downsampling long laps is the remedy if it becomes one.
  50. The viewer shows one course at a time (c for the next): on random
      courses each recording has one lap on each validation course, and their
      trails are those of the same course in earlier recordings.
  51. No real drone yet (phase 14): its profile (mass, inertia, rotors'
      thrust and torque on a stand, motor lag, hitbox), measured, and a
      policy trained for it (`riendas/FIRST_FLIGHTS.md`).
  52. No battery model (decided in phase 12 for phase 14, left out in phase
      14 with the author's agreement): only a real drone's discharge can
      give one; until then the drawn maximum rotor speed (85-100 %) covers it.
  53. The latency of the real chain is not measured: the stand-in gives ~4 ms
      from a sample to its command in Claude's workspace (two processes on
      one computer), and on the author's Windows computer median 4.5 ms, 95 %
      6.0 ms, max 26.7 ms (163 commands; December 2026); a real link (the
      companion computer, a serial line, motion capture) adds its own. The
      randomised 0-40 ms stays a choice (`NARROWED` draws 5-30 ms, phase
      14b; the policy over PX4's loop flies its thirds alike).
  54. Positioning indoors is not decided: no motion-capture lab is known.
      The design assumes motion capture (phase 12); onboard vision (visual
      odometry, optical flow) would have larger errors, and EKF2's external
      vision and its delay are not set up yet.
  55. (Closed in phase 14b: PX4's rate loop modelled, `jinete.px4`, checked
      against PX4's log, trained over with its K drawn per drone; measured
      from inside, its rise is 129-134 ms against Jineta's 64-67 ms, its
      delay 19-21 ms against 15 ms.) What is left: a real drone's own PX4
      parameters (`PX4RateParams`) for its training (phase 15: a drone file
      reads them from its QGroundControl parameter file; the real drone's
      file is still to come); the loop runs at the
      environment's 100 Hz (250 Hz in SITL, 800 Hz on a flight controller:
      100 Hz instead of 250 Hz moves the response by less than 1 ms).
  56. (Phase 15: `python -m riendas.sih --drone` sets SIH, the allocation and
      PX4's rate loop from any drone file.) SIH is simpler than Jineta's Iris: linear drag (the rotor drag at
      hover), one arm for roll (the mean of the Iris's 0.22 and 0.20 m), one
      thrust lag (the mean of 12.5 and 25 ms), no ground effect, GPS and a
      magnetometer instead of motion capture. SITL tests PX4, not the
      physics. Phase 14b: SIH's ground stops forces but not moments, so a
      drone on its floor turns as soon as it is asked (phase 11's commands
      replayed: 37 deg of pitch in 0.3 s, 15 deg on Jineta's gear); SITL's
      take-offs are no reference. The policy over PX4's loop crosses SITL's
      gates on Jineta's schedule (within ~0.05 s) and touches the last one,
      which Jineta passes at 4.3 cm: SIH's linear drag is the likeliest
      difference (the rotor drag is the number the policy is most sensitive
      to).
  57. The Windows parts of SITL are not run here: WSL2 with mirrored
      networking, PX4's setup script, `python -m riendas` reaching PX4 in
      WSL2 (`riendas/SITL.md`); the author's to run. PX4 was built here from
      main (commit b5f21ea) with its Python tools taken from their sources.
  58. The stand-in is not PX4: it checks nothing before arming, its estimate
      is the true state, its Hold and Land are Jineta's velocity autopilot,
      and its offboard-loss failsafe is Land (PX4's depends on
      COM_OBL_RC_ACT, set to Land by `riendas.sih`).
  59. The classical baseline over PX4's rate loop flies 34 % of the narrowed
      lab's drones (6.97 s), against 64 % over Jineta's: its attitude loop
      was tuned over Jineta's rate loop. Retuned for PX4's (or flown through
      PX4's own attitude loop) it would be the time to beat again.
  60. PX4's loop in training reads its own gyro noise, drawn apart from the
      estimator's (the same statistics, other samples); a real drone has one
      gyro for both. Its bias (0 in the lab) PX4 would estimate and
      subtract.
  61. Not in PX4's loop model: its land detector (slower than the `landed`
      rule: PX4 starts integrating later after a take-off; seen in its log),
      the gyro's notch filters (off by default), gain compression (off for a
      multirotor), the battery scale (off), airmode (off), PX4's estimate of
      the gyro's bias.
  62. The policy over PX4's loop was trained in Claude's workspace (2
      workers, 512 drones): in the randomised lab it stopped at ~20 of the
      training's 64 drones after ~4 M steps. The author's run of the recipe
      (10 M of warm-up, 20 M in the lab, 1024 drones, 8 workers) is to be
      measured (`examples.sensitivity --px4-loop`) and flown through the
      stand-in (`--lab --px4-loop`) and SITL. Run on the author's computer
      (December 2026, the recipe as written): the warm-up finished laps from
      6.5 M steps on (best 3.466 s, 10.1 cm); the randomised lab took its
      evaluations from 7 to 16 of 64 drones by 10 M and back to ~12 by 20 M,
      its return still rising (more gates crossed, not more laps). On 1024
      drones never flown its last agent flies 10.0 %, its best 15.6 %,
      against 31.0 % for `policies/px4_course.npz`, which stays. Both
      warm-ups start alike (7.3 % and 7.4 % of the same 1024 drones), so the
      difference grew in the lab: one run of each (other seed, 1024 drones
      against 512) cannot tell why; RL runs differ a lot. The author's agents
      fail the same numbers, harder: the least rotor drag (0 %) and the
      lowest thrust-to-weight (0-0.6 %). To try when it matters: the lab
      stage again from the author's warm-up with `--drones 512` and another
      `--seed`, to see whether the drone count or chance made the
      difference.
  63. The sensitivity splits drones by numbers drawn together: a third's share
      averages the other numbers, so it shows which number matters, not how
      much alone (one number at a time would need a flight per value).
  64. (Closed in phase 15, step 1: the stand-in's latency is the total, each
      command due at its sample's time plus the latency; `--lab` is 20 ms in
      all, as the environment's.) The stand-in's `--lab` adds its 20 ms of latency on top of the
      network's, so the total (~21-25 ms) is more than the environment's 20
      ms: there `policies/px4_course.npz` touched a gate in 3 of 3 laps (in
      Claude's workspace), and with `--latency 0.016` it finished 2 of 2
      (3.65-3.71 s). On the author's computer (network median 4.6-5.3 ms):
      `--motor-lag --ground-effect --px4-loop` finished in 3.360 s (4.7 cm),
      `--lab --px4-loop --latency 0.015` in 3.644 s (10.4 cm). To fix:
      `--lab`'s latency should be the total, the network's measured share
      taken off it.
  65. The X500's numbers are PX4's Gazebo model's, not a measured X500 V2's:
      its body drag is the generic rule (as the Iris's), its moment constant
      (0.016) is not PX4's (0.05: normalised out of the mix, noted), its
      thrust and motor lag are the model's. A real one is to be measured
      (`riendas/FIRST_FLIGHTS.md`).
  66. The course checks are choices: a way is a straight 0.5 m in and out
      of a gate, sampled on the safe side (up to 5 cm too cautious); a drone
      must fit a gate level and centred (one that would fit only tilted is
      refused).
  67. An agent keeps its world, but a training's measures beyond its own
      (`train_realism`'s phase 11 policy and baseline) are the first
      course's with the Iris; on another course or drone only the agent is
      measured. `examples.realism_policy` still flies the Iris on the first
      course.
  68. A recording keeps its course and its drone's shape, not the agent's
      world (the agent saved beside it has it). The agents of phases 11 to
      14b keep their label, read as before.
  69. (Closed in phase 15b: from a copy of the path follower slowed down,
      256 of 256 drawn drones in 8.65 s; the author's three trainings from
      the Iris's policy and why they failed are in phase 15b's entry.) The
      X500 was not trained in its randomised lab.
  70. (Closed in phase 16: from the automatic teacher, 6.79 s and 97.3 %
      on the first course, PPO taking little off; loose end 76.) The
      X500's policy is its teacher's copy
      (8.65 s; 0.25 M steps of PPO after it made it slower, 8.96 s), not
      faster than a classical controller. Ways to try: a longer refinement; an observation of the
      drone's thrust, PX4's hover thrust estimate (`hover_thrust_estimate`,
      in [0.1, 0.9]; whether it reaches a companion computer over MAVLink
      is not checked, else `riendas` estimates it), so a policy leans as far
      as its drone can; memory (past observations).
  71. (Closed in phase 16: the automatic teacher stops half way down its
      stop run; its copy stops less well, 102 of 128 X500s, PPO 92.2 %;
      loose end 75.) The teacher cannot stop: the X500's laps end at the
      last gate (`--no-stop`), and a real flight needs the stop.
  72. (Closed in phase 16: `imitation.TEACHER` removed, the automatic
      teacher plans for any drone and course.) `imitation.TEACHER` is
      chosen on the first
      course with the X500;
      another course or drone may need other settings (the imitation
      refuses when no demonstration finishes). The fit's falling step is a
      choice: a constant one flies as well (phase 15b, step 1).
  73. The automatic teacher's path is checked with the drone as a sphere
      of its reach (phase 16, step 1): cautious for a flat drone, which
      could pass closer level (a gate whose centre leaves the sphere no
      margin is refused). Not checked with the hitbox turned to the
      planned attitude (phase 16, step 2: the sphere is robust to a drone
      tilted otherwise than planned).
  74. (Closed in phase 20: where the policy sees the hover thrust the teacher
      works with each drone's mass, never more than the average's, which was
      worse; without it, as said here.) The automatic teacher's thrust is asked for the drawn drones on
      average and its feed-forward has no margin: the X500 with its weakest
      thrust and most drag at once (73 % of the profile's thrust per unit
      mass, drag x 2) takes off slowly and crashes on the first course
      (the Iris finishes, 1.2 s late). PX4 learns a drone's hover thrust in
      flight (its hover thrust estimator, MPC_USE_HTE); the teacher could.
  75. The teacher's tracking error grows with its acceleration: the Iris
      (planned up to 45 degrees) finishes 95 % on 5 of 11 fresh courses,
      the X500 on 8; its errors are 0.2-0.5 m where the path turns fast,
      the crashes on frames near the path. The copy with the stop is
      weaker than its teacher (it brakes worse after the finish).
  76. (Closed in phase 20: the hover thrust seen and each drone timed for its
      own thrust, 6.81 to 6.12 s at the same safety.) PPO makes the teacher's
      copy safer, not faster: on the first
      course 92.2 % to 98.8 % that finish and stop in 0.74 M to 2.95 M
      steps, the lap 6.8 s throughout; on 12 random courses 79 % to 94 %
      on average, the lap within 0.1 s (the other assistant's hand-timed
      teacher went 5.91 to 5.79 s). With a time weight of 1.5 against a
      crash of 12 and a spread of 0.035, it does not trade safety for
      time. Tried in phase 17 (Claude's workspace, one run each, 0.74 M
      steps): a time weight of 6, 85.5 % in 6.84 s (less safe, not
      faster); the teacher timed for the nominal X500 (4.60 s), 1 of its 96
      demonstrations finished. Not a matter of weights: a lap every drawn
      drone survives is the weakest's while the policy cannot tell which
      drone it flies (loose ends 70, 77); the next step is the drone's
      thrust as an observation and a teacher timed for each drawn drone.
  77. (Closed in phase 20, as 76.) The schedule asks for the weakest drone's thrust and the most drag:
      a strong drone is held to it (it flies within 0.06 s of the schedule
      on average). A policy cannot tell which drone it flies (loose end 70:
      an observation of the drone's thrust).
  78. (Closed in phase 17, step 2: the survey flies its courses
      `--workers` at a time and keeps their laps for the viewer.) The
      survey flies the teacher and the copy in one process (its
      `--workers` only for PPO) and records no laps: 2 h on the author's
      computer, nothing for the viewer (its agents can be recorded with
      `examples.record_agent`).
  79. Phase 16's survey refined its copies with no overrun penalty (0 per
      metre after the finish) where `train_realism --teacher` had 1: its
      PPO numbers (78 % to 95 % for the X500 on 6 courses, 80 % to 93 % for
      the Iris) are with 0. Found in phase 17, when both came to call
      `teacher.learn` (now 1 for both); not measured again.
  80. The survey's speed with its courses in parallel is not measured on
      the author's computer (in Claude's workspace two courses on two
      workers took the time of one); PPO's courses still go one at a time.
  81. (Closed in phase 19.) At most four workers by default
      (`taller.train.MOST_WORKERS`). Measured on the author's computer (Intel
      family 6 model 165, 8 cores, 16 threads; Windows 11), X500, first course:
      - `tools.benchmark_windows` (Quick, the viewer drawing 64 X500s; two
        rounds): 4 workers 360 and 350 s, 8 workers 361 and 351 s, 16
        workers 464 and 442 s; viewer 55 and 60, 49 and 58, 42 and 52
        pictures a second. The policies finished 239, 244 and 231 of 256
        drones (teacher 249), the same in both rounds: another number of
        workers draws other drones, like another seed, so this does not
        rank them.
      - `tools.where_time_goes` (no viewer), one PPO update, simulating +
        learning: 1 worker 4.21 + 1.33 s, 2 3.91 + 1.23, 4 3.72 + 1.23,
        8 5.92 + 1.21, 16 7.13 + 1.19.
      Sharing 96 drones among processes hardly helps: a step of 12 drones
      costs nearly what one of 96 does (loose end 90). In the benchmark an
      update took 9.2 s with 4 workers against 4.95 s in this script (loose
      end 91). Before that:
      Phase 17's default (737 280 steps of PPO over every core) was
      phase 16's recipe. Measured on the author's computer (December 2026,
      after phase 17; X500, first course, the defaults): 5 min 28 s with
      16 workers (`os.cpu_count()` counts logical cores: 8 physical, two
      threads each); whether 8 workers would be as fast is not measured.
      The teacher 97.3 % of 256 drawn drones in 6.84 s, the policy 90.2 %
      in 6.79 s (3.5 % crashed after the finish, 0.4 % did not stop),
      closest approach 2.1 cm: worse than its teacher (loose end 85).
  82. The demo's chase shot looks down on the drones from 4.5 m above:
      lower, the camera passed behind the pillar (seen). A camera that
      avoids the course's solids is not written; the film's camera knows
      nothing of them.
  83. The demo shows the policies of the author's runs measured again in
      Claude's workspace (the same numbers); a demo of `taller train`'s
      own output (its folder) is not scripted: `examples.demo` takes the
      three policies of `policies/`.
  84. The video (11.4 MB) and its loop (7 MB) live in the repository
      (`docs/demo/`); GitHub plays a GIF in the README but not an MP4 from
      the repository (a video uploaded to an issue or release would play
      inline).
  85. (Closed in phase 20: the author's Standard runs finished; the Iris's
      summary, 256 of 256 against its teacher's 255, no warning.) Both changes implemented. Standard uses 2,949,120 steps and
      both interfaces warn when fewer measuring drones finish and stop.
      Quick on the author's computer (seed 0, 4 workers): 239 of 256
      against the teacher's 249, and the warning shown. The result of a
      Standard run there remains to be checked.
  86. (Closed in phase 18, step 3.) The viewer keeps the summary in
      sight and scrolls the list of laps. Checked with 64 drones.
  87. Progress on every update and explicit replacement implemented.
      Linux tests cover refusal, rollback, backups and the final run axis.
      Replacing a run on Windows while the viewer has it open: loose end 92.
  88. The Iris's 3D model (PX4-SITL_gazebo-classic, `models/iris`) comes
      from a repository with no licence file; its `package.xml` says BSD.
      The portable build omits iris.glb and uses the shape until verified.
  89. The Iris's 3D model's legs reach 11 mm below the bottom of its
      Gazebo collision box, which is its landing gear in Jineta (the X500's
      pads, 2 mm below): standing on the floor it is drawn 1 cm into it.
      Gazebo's own model has the same difference; the model is not moved,
      as it must sit on the physics' centre of mass.
  90. The simulation is ~75 % of a training update and does not speed up
      with processes at 96 drones. The batch engine does more drone-steps
      a second with more drones (section 6, phase 10's table), so more
      drones with fewer steps each could train the same amount sooner. It
      changes the learning recipe: to try with its own measurements, not in
      phase 19.
  91. (Closed in phase 19.) Trainings ran slower in the app than in a
      terminal in front: with the same X500, course and 4 workers, 7.4 to
      8.9 s an update with the 3D view closed, 8.5 to 9.4 s in the benchmark
      with it open. Every training process now asks Windows for full speed
      (`parallel.full_speed`): 5.3 to 5.7 s, a Quick run in 217 s (350 and
      360 in the benchmark), its log equal number for number except the
      times. One run, so how much comes from the request is not proven: in
      `tools.where_time_goes --background` it gained 3 to 11 % (112, 121,
      124 products a second against 125, 128, 127).
  92. Not tried on Windows in phase 19 (each has its tests on Linux):
      `Jineta.exe` on a computer without Python and offline; editing and
      saving in Builder with the native dialogs; replacing a run, also with
      the viewer on it; closing the window while training; a recent file
      that moved. `docs/WINDOWS.md` lists the steps.
  93. The automatic teacher without the hover thrust (`--no-thrust`) keeps a
      fault found in phase 20: past the finish, a drone that braked early speeds
      up again and can hit the wall behind the last gate (63 of 1024 drawn Iris).
      Left there so that it stays the teacher the earlier numbers are of.
  94. A training's seed moves its policy: four seeds of one recipe gave 98.0 to
      99.0 % of 2048 drones in 5.99 to 6.44 s (and 97.2 to 99.4 % with another
      reserve), more than most changes of recipe tried: one run of each cannot
      tell two recipes apart. Training a few seeds and keeping the best costs
      only time; `taller train` does not do it by itself. The author's three
      seeds: 99.4, 98.5 and 97.9 % of 1024, and told a hover thrust 10 % too
      high, 98, 70 and 68 %: how much a wrong number costs is the seed's too.
  95. The hover thrust a policy sees stays the same during the lap, with an error
      of at most 3 % in training. The hover measures it far better, but a real
      battery sags in the lap, more at full thrust than in a hover: how much is
      to be measured on the real drone (phase 24). By phase 22's batteries, full
      throttle takes 3 to 29 % of the thrust by sag, a hover almost none: a hover
      thrust measured in a hover makes a drone look stronger than it is at full
      thrust. To be corrected in `riendas` before the
      first real drone.
  96. The weakest eighth of the drawn X500s (thrust-to-weight below 1.40) has
      almost no reserve: its schedule is the weakest drone's, as before phase 20,
      and nearly every crash is one of them. Slower schedules for them would be
      safer; they were kept no slower than before.
  97. (Closed in phase 20, step 7, confirmed by the author's survey.) Flying each drone at its own pace is harder
      to copy: of 96 demonstrators the copy depended on the draw, and a short PPO
      did not win it back. The teacher flies 384 now.
  98. The strongest third of the drawn Iris still crashes on random4: 62 and 68 %
      of it finish after PPO with 384 demonstrators (two seeds; 81.6 and 85.2 %
      of all, 91 % as before phase 20 with one seed); the author's survey, 85.9 %
      against 91.0 %, the only one of its 12 trainings clearly worse than
      before. A reserve that depends on
      the course is to be tried.
  99. (Closed: the author used the course editor in the Windows app, December 2026,
      and it works.)
  100. The rule for a gate's place in the room (`campo.course`) takes its farthest
      corner in every direction: a gate 2.6 x 1.4 m cannot have its centre under
      1.62 m, though its frame would stand on the floor at 0.8. Cautious and simple
      (phase 8); it shows now that gates are dragged about.
  101. (Closed: the author used the hangar in the Windows app, December 2026, and it
      works.)
  102. Nobody has measured the motors' lag the hangar gives (27 to 99 ms, from masses
      and sizes). It decides the gains and how far a drone leans, and it is several
      times what PX4's models use for the Iris and the X500 (12.5 ms up, 25 down).
      One step of thrust on a bench would settle it, before any other estimate.
  103. The gains of PX4 the hangar writes are designed, not flown (margins of 3 and 50
      degrees on a linear loop). On a real drone they are where to start its tuning.
  104. Estimated in the catalogue, and said on screen: the landing gears of the Tarot
      650 and the X650, tube walls, wiring, battery resistances; the 7 inch frame,
      whose front arms are swept back, is a true X here.
  105. `drones/x500.yaml` does not stand quite still: its friction on legs 22 cm tall
      is too stiff for RK4 at 100 Hz (a mode grows 3.3 times a step until it slides
      at 1.3 cm/s on the floor). Found with the hangar's drones, which are kept
      from it. It only shows before take-off; a slip speed of 0.3 m/s instead of
      0.2 ends it, but the policies kept were trained with the file as it is
      (phase 22c).
  106. The 10 inch leaves 4 % of its drawn drones moving after the finish, all with
      slow motors (step 8): a stop that depends on the lag is to be tried (phase
      22c).
  107. The parts of phase 22b have not been seen on a graphics card: checked in Chrome
      on Linux, drawn by the processor. How smooth a hangar's drone and 64 of them are
      on Windows is the author's to say; `docs/WINDOWS.md` has the steps.
  108. The three racing pairs' motor height in the catalogue (31.35 and 34.7 mm) holds
      the threaded shaft, so `guarnes.build` puts the propeller 14 to 15 mm too high,
      and the motor's weight with it. The bells are about 18.5 and 20.3 mm, on their
      pictures. Worked out with that: the inertia grows 0.4 % in roll and pitch on the
      5 inch, 1.6 and 1.1 % on the 7 inch, and the centre of mass is 2 and 1 mm lower
      (phase 22c).
  109. The Source One V5, on TBS's plans: its arms are at 40 degrees from the sideways
      axis, not 45 (rotors 72.6 mm forward and 86.6 aside; here 79.9 both), its top
      plate is 158.7 x 36 mm and the two below 102.6 and 98.7 x 42.5 (here two of
      150 x 45), its arms 8.4 mm wide at the waist and 12 near the root (here 13)
      (phase 22c).
  110. The X650's legs, on Holybro's drawing (docs.holybro.com, Dimensions): about
      329 mm from the middle of the plates to the floor, 317.8 mm between skids of
      326 mm, plates 29 mm apart. The catalogue had estimated 250, 290, 280 and 34.
      The AIR2216II is 27.7 x 31 mm (estimated 28 x 30) (phase 22c).
- Phase 14 applied on the author's computer (December 2026): its full test
  run passed on Windows, after two Windows-only faults of UDP sockets that
  Claude's Linux workspace cannot show (WinError 10022 and 10054, step 4's
  entry).
- On Windows, two windows (`python -m riendas.standin`, `python -m
  riendas`): phase 11's policy finished the lap through the stand-in in
  3.235 s, closest approach 0.130 m, as in the environment; offboard, armed,
  Hold at the finish; latency from a sample to its command median 4.5 ms,
  95 % 6.0 ms, max 26.7 ms.
- Phase 14b done in Claude's workspace (December 2026): PX4 SITL built again
  there (PX4 main at b5f21ea; three submodules on gitlab.com could not be
  fetched and are not needed for SITL: `GIT_SUBMODULES_ARE_EVIL=1`; a
  `ccache` stand-in), flown with its logger at full rate; the whole phase
  checked step by step (every step's commit with the full test run).
- Phase 14b applied on the author's computer (December 2026): the new policy
  flown through the stand-in on Windows (loose end 64) and the recipe trained
  (loose end 62). From then on Claude may read the author's repository folder
  on his computer (read-only, through the Claude desktop app) to see runs and
  logs for itself.
- Phase 15 done in Claude's workspace (December 2026): every step's
  commit with the full test run; the viewer's preview looked at in headless
  Chrome; PX4's and QGroundControl's sources read for the formats and
  defaults; an X500 trained there and flown through the stand-in in its
  world (step 9).
- Phase 15 applied on the author's computer (December 2026); its X500
  trainings there are in phase 15b's entry.
- Phase 15b done in Claude's workspace (December 2026): the other
  assistant's code applied to phase 15's commit and its full test run
  passed, its run reproduced (the same numbers), its agents measured with
  Claude's scripts, then the step written and checked as any other.
- Phase 15b applied on the author's computer (December 2026); the X500's
  imitation trained there (`runs/x500_imitation`, PPO slower than the
  copy) and a faster teacher from another assistant checked in Claude's
  workspace (both in phase 15b's entry, after its steps).
- Phase 16 done in Claude's workspace (December 2026): its plan agreed
  with the author (section 5; he asked for Claude's recommendation on
  every choice); every step's commit with the full test run; the teacher
  flown on drawn drones for every choice, the training run (X500, first
  course, with and without the stop) and the survey (seeds 7 and 2026)
  measured there; applied on the author's computer with the full test
  run (1328), its long runs measured there (section 5, phase 16, step 6).
- Phase 17 done in Claude's workspace (December 2026): its plan agreed
  with the author (section 5; he asked for Claude's recommendation on every
  choice and for the whole phase at once); every step's commit with the full
  test run and its mistakes made on purpose; the author's runs read from his
  computer (read-only) for the demo and the policies; the demo filmed there
  with Chrome (Playwright) and ffmpeg.
- Phase 17 applied on the author's computer (December 2026); `taller
  train` run there with its defaults (loose end 81).
- Phase 18 done through step 4 and the new demo in the author's
  repository (`a540ece` includes both). Step 5 checked in Codex's Linux
  workspace with Chromium. The native window on Windows and performance
  on the author's graphics card remain for that computer (47 and 48).
- Phase 19 after `b5441a7`. The ten step packages are prepared. Linux
  checks covered a real two-worker X500 run, cancellation, the Chromium
  desktop page connected to Python with a test bridge, and the portable
  recipe's Linux equivalent including a spawned worker. One update of
  30,720 steps selected a 50,976-step copy. The policy finished and stopped
  202 of 256 against 249 for the teacher. This checks the warning and
  accounting only. Final Linux run on Python 3.13.5 with Chromium,
  Playwright and Node.js: 1,403 tests passed in 683.84 s on two pytest
  workers, no skips. Ruff check and formatting passed. The portable
  Linux ZIP also passed its child-process check after extraction to
  a directory with spaces. A PowerShell 7 rehearsal on a disposable
  local clone verified all ten Git trees, failure stops and retries.
  It used simulated test exits and push, with real Ruff and local Git.
- Phase 19 closed on the author's computer (December 2026): the portable
  build made and used there, a training started, watched, stopped, reopened
  and exported from the app, and the workers chosen from his measurements
  (loose ends 81, 91; open: 92).
- Phase 20 done (December 2026): written and checked in Claude's workspace,
  with PX4 SITL built there again for the hover and the lap; applied on the
  author's computer in two deliveries (steps 1 to 6 together, then 7) with the
  full test run after each; its long trainings and surveys run by him, the last
  ones read from his computer (read-only) with the two policies kept.
- Phase 21 written and checked in Claude's workspace (December 2026); tried by the
  author on Windows and closed. Phases 22 to 24 agreed with him (section 5).
- Phase 22 written and checked in Claude's workspace (December 2026): Studio read at
  4f812f5, the makers' pages for every part, the five trainings run there.
- Phase 22 applied on the author's computer (December 2026, `cb111ba`): the same
  files as in Claude's workspace, by the block that commits only if ruff and the
  tests pass. Its screen is still to be tried in the Windows app (loose end 101).
- Phase 22b written and checked in Claude's workspace (December 2026): the frames'
  plans and pictures read at their makers', a trial shown to the author first, the
  frame times measured there without a graphics card.
- Next: the author says how the parts look and move on Windows (107); then phase
  22c, whose steps (section 5) he approves before any code. New chat in the Project:
  "Seguimos con Jineta, fase 22c: cabos sueltos". After it, 23 (the library). The first
  real drone (24;
  `riendas/FIRST_FLIGHTS.md`; loose ends 95, 102 and 92 first) waits for a drone:
  which one, which place and which positioning system decide everything else.

## 8. Working with Claude and Codex

The author asked Codex to continue this workflow from phase 18, step 5.
The agreements below apply to either assistant. Use the checked-out
repository and this document for context. Access to a local folder or
a separate Project in one tool does not carry over to another.

- **Language:** replies in Spanish; code, comments and commits in English.
- **Teaching first:** explain every new concept (physics, maths, machine learning,
  Python, Git or commands) before using it, with intuition and analogies. The
  author writes or pastes the code, runs it locally and reports back. Visual
  explanations are welcome when a concept is hard to picture.
- **Small verified steps:** each step ends with tests passing (`pytest -n auto`),
  ruff clean, and a commit + push. From phase 14b on (agreed in December 2026),
  by phases: Claude does and checks the whole phase (every step with the full
  test run in its workspace) and hands over the zips with one block that
  expands them, commits each step (the author commits: the author is the
  commits' author, no Claude attribution lines), runs ruff and the full
  tests once, and pushes only if they pass. Trainings and anything that
  needs the author's computer stay the author's. Applying phase 14, each
  step ran only its own tests and the full run came once at the end, before
  the push.
- **Accuracy:** Claude checks what it states against the real repo and by running
  the code (test counts, numbers, behaviour) before handing it over. When something
  could not be verified, it says so.
- **Honesty:** if something is wrong or could be better, Claude says so even when
  not asked.
- Claude never commits to the repo (its access to GitHub is read-only): it hands
  over complete files as a zip per step with the repo's folders, which the author
  keeps in `..\buffer` and expands over the repo
  (`Expand-Archive -Path "..\buffer\<zip>" -DestinationPath . -Force`). Files to
  delete or move are named with their `git rm` / `Move-Item` command. When a change
  touches several places of one file, Claude gives the whole file: partial
  insertions lose imports and blocks. Each step ends with one block of commands
  (asked by the author): the checks, then the commit (one-line message) and
  push, guarded so that nothing is committed if a check failed (each check's
  `$LASTEXITCODE` gathered in `$ok`; `if ($ok) { git add -A; git commit ...;
  git push } else { ... }`).
- Claude checks every push against its own copy (same files, `ruff check`, the
  tests) before going on. Its working copy carries local commits that never leave
  the workspace. Package versions in Claude's workspace can differ slightly from
  `requirements.txt`; the author's run is the reference.
- **End of each phase:** update this document (roadmap, conventions, decision log,
  current state, loose ends), hand it over to be committed, and update the copy in
  the Project.
- **Session hygiene:** Claude must tell the author when to start a new chat — at
  the end of a phase block, or when the conversation is getting long enough that
  older details risk being lost. Before switching, make sure this document is up
  to date. A new chat starts inside the "Jineta" Project with:
  "Seguimos con Jineta, fase N: <topic>".
- If a chat stops or breaks mid-task, open a new one in the Project: the repo and
  this document are the source of truth, not the chat history.
- **A phase plan is a contract.** When a phase spans several chats, the step list
  in section 5 (with its ✅ marks) is followed as written; changing it is a decision
  to discuss and record, not something a new chat does on its own.
- Vehicle parameters come from open sources, each number with its source in a
  comment.
