# Jineta — Design Document

> Living document: what holds today, the plan of the phase in course and what is
> open. Update it at the end of each phase. It lives in the repo and in the claude.ai
> Project "Jineta", so every new chat there starts with full context.
> `HISTORY.md` (in the repo) has the closed phases: their steps, the reason of every
> decision ("the decision log", "phase N's entry") and the loose ends closed. It is
> looked up when a question needs it, not read at the start of a chat.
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
`HISTORY.md`, phase 7's decisions), not a command only the simulator understands.

**Final goal:** any user builds the environment and the drone profile they need for
their purpose (a course, a warehouse, an inspection route; a racing quadrotor, a
heavier camera drone) and trains a drone for it, with the confidence that the
simulated vehicle behaves like the real one.

**Where it stands (end of phase 22b):**
- **The engine** (phases 1 to 9): a 6-DOF rigid body, a quadrotor with its autopilot, a
  fixed wing with its own, a Kalman filter; rooms with obstacles and gates read from
  course files, collisions, a referee that times the lap; and a batch engine that flies
  many drones at once, equal to the reference one to rounding.
- **The MVP works** (phase 11): PPO, written here in NumPy, taught the Iris to fly the
  first course in 3.23 s; the classical baseline takes 6.77 s.
- **Realism** (phases 12 and 14b): motor lag, ground effect, estimated state, latency,
  PX4's own rate loop, and a different drone drawn every episode.
- **From two files to a policy** (phases 15 to 17 and 20): `python -m taller train
  <course> <drone>`. A teacher worked out from the drone's and the course's files, with
  nothing tuned by hand, is imitated and refined, each drone at its own pace. On the
  author's computer, the X500 on the first course: 99.4 % of 1024 drawn drones finish
  and stop, in 6.12 s on average.
- **Towards PX4** (phases 14 and 20): `riendas` flies a policy over MAVLink, offboard;
  that policy finishes the first course through PX4 in software-in-the-loop, 9 of 9. No
  real drone has flown yet.
- **A Windows program** (phases 13, 18, 19, 21, 22 and 22b): `Jineta.exe` writes, checks
  and shows courses and drones, trains, and plays what was learned. Courses are built in
  3D with the mouse, and drones from their parts, 5 to 15 inches; each part is drawn as
  the real one, the same on every screen, with no effect on how it flies.

Next, as agreed with the author: a short phase for the loose ends (22c) and a library of
real drones (23); the first real drone (24) waits until he has one. What each phase left,
with its numbers, is in `HISTORY.md`.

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
  rate loop with the drone file's ranges, 96 demonstrators, or 384 where each
  drone flies at its own pace (phase 20), PPO's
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
- **The engine's choices:** RK4 with a fixed step of 100 Hz; what a controller commands
  is held for the whole step. `force_moment(t, state)` returns the forces but gravity,
  which the rigid body adds itself. Gravity is constant. Aerodynamics come from
  coefficients, never from a 3D model, which is only for the eye.
- **Shapes** (`campo`) are signed distances, positive outside, for one point (3,) or many
  (n, 3). A room has a floor corner at the origin: 0 <= x <= length, 0 <= y <= width,
  -height <= z <= 0. Obstacles and gates turn only about the vertical. Of two events in
  one step, the one whose interpolated moment is earlier counts.
- **Another drone than `drones/x500.yaml`:** the hangar's X500 has the thrust of its
  maker's bench, half as much again as PX4's model. The hangar builds quadrotors in X
  only; its PX4 gains are the fastest with a gain margin of 3 and a phase margin of 50
  degrees at 100 Hz (`guarnes.tuning`); its battery's voltage does not fall in a flight.
- **The interface is sober** (the author's choice, December 2026): Mantine, its look in
  `theme.js`, `style.css` and `desktop.css`; as a CAD program: neutral dark greys, square
  corners, thin lines, small type, docked panels. Colour only where it means something:
  steel blue for what is selected or acts, amber for the gates, green and red for how a
  lap ended; the drones' parts have their makers' colours. Windows's own typefaces;
  nothing is loaded from the internet. In English. JavaScript, not TypeScript. Labels in
  the 3D scene are sprites, not DOM over it, so that they are filmed.
- **Python judges, the page draws:** no rule of a course or of a drone is written again in
  JavaScript, but a gate's margin to the walls while it is dragged, and the solids drawn,
  tested against the collision model. Gates and obstacles count from 1 on the page, from
  0 in a file. The file is the course or the drone: a screen writes its text, and what
  was not changed keeps it byte for byte.
- **The app** stays a desktop window drawn with web technology (WebView2, three.js): to be
  thought over only if drones are ever trained from camera images. One window per user,
  one training at a time. Standard (96 updates, 2 949 120 steps) is the default, and a
  policy that finishes less than its teacher is warned about.
- **What a measurement needs:** absolute speeds are those of the author's computer; in
  Claude's workspace, whose machine changes, only ratios within one session count. One
  thing changes at a time. An agent is chosen on some drones or courses and measured on
  others it never saw.
- **Tests are tested by breaking the code:** each step makes plausible mistakes on purpose
  (a sign, R for its transpose, a reset forgotten); one that no test sees gets its test,
  or the reason why it changes nothing.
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
├── DESIGN.md       # what holds today, the plan and what is open
├── HISTORY.md      # the closed phases: steps, decisions, loose ends closed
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
| 22 | Hangar: a drone built from parts (frame, motors, propellers, battery, load) | ✅ Done |
| 22b | Parts that look like what they are: carbon, motors, blades, wherever a drone is drawn | ✅ Done |
| 22c | Loose ends: the ones worth fixing now, and the list put in order | Next |
| 23 | A library of real drones, to fly, compare and start from | Planned |
| 24 | The first real drone (21 until December 2026) | Waits until the author has one |

Each phase's step plan is drawn up with the author at its start and written here.
What the closed ones did, step by step, is in `HISTORY.md`, section 2.

**Phases 22c to 24 — their order agreed with the author (December 2026).** The steps
of each are drawn up with him at its start, as always.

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

The decisions of the phase in course; those of the closed ones, with their reasons, are in
`HISTORY.md`, section 3. What still holds of them is in section 3 here.

Before phase 22c:
- **This document was split** (agreed with the author, December 2026): it had grown to
  509 kB, too much to be read whole in one chat, and most of it told how closed phases
  went. That is in `HISTORY.md` now, word for word. Every decision was read again, and
  the rules that were only in the log and still hold were added to section 3.
- **`HISTORY.md` is only in the repo**, not as a document of the Project: it is looked up,
  not read.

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
  `EditorScene.jsx`, `CourseEditor.jsx`; `window.pista` is what its keys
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
- `tribuna/app/src/hangar/` — its screen (phase 22); `editor/widgets.jsx`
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
- Tests (1721 at the end of phase 22b, the page's JavaScript tests among them; how to
  run them all is in section 2). What each group checks, up to that phase, is in
  `HISTORY.md`, section 5.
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
- Loose ends still open, on purpose (each has its moment). The numbers that are missing
  are closed: `HISTORY.md`, section 4.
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
  6. Body drag is the weakest number: generic PX4 ballistic coefficient, and a
     placeholder for the vertical axis. The resulting top speed (20.7 m/s at 45°)
     is plausible but not validated against any Iris measurement.
  7. Rotor effects left out: axial-inflow thrust loss, rolling moment, gyroscopic
     moments; rotor inertia (1–3 %) left out of the Iris inertia. (The ground
     effect came in phase 12, step 3; the ceiling effect is loose end 44.)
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
  30. (Half closed in phase 12, step 6: each drone of a batch can have its own
      numbers.) A batch has one course. Phase 11 trains on random courses with
      a batch per course (`CourseSetEnv`), which costs speed with small batches
      (decision log); a course per drone in the batch engine needs per-drone
      arrays of gates and obstacles.
  31. The batch rounds of the swept check end with the slowest drone, so a rare
      near miss of a few micrometres (a few thousand rounds, loose end 26) holds up
      its whole batch for that step.
  36. The action envelope stays the autopilot's (decided at the start of phase
      11): the policy beat the baseline within it. Widening it (PX4's
      documentation suggests 720 deg/s for acro pilots) is for an agile profile
      (loose end 9).
  37. The baseline is a robust pure-pursuit follower, not the classical optimum;
      a minimum-time trajectory through the gates with a tracking controller
      would set a harder time to beat. The sweep's robustness test (four copies
      at 2 %, 5 cm) is a choice, and the best lap is sensitive to it.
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
  73. The automatic teacher's path is checked with the drone as a sphere
      of its reach (phase 16, step 1): cautious for a flat drone, which
      could pass closer level (a gate whose centre leaves the sphere no
      margin is refused). Not checked with the hitbox turned to the
      planned attitude (phase 16, step 2: the sphere is robust to a drone
      tilted otherwise than planned).
  75. The teacher's tracking error grows with its acceleration: the Iris
      (planned up to 45 degrees) finishes 95 % on 5 of 11 fresh courses,
      the X500 on 8; its errors are 0.2-0.5 m where the path turns fast,
      the crashes on frames near the path. The copy with the stop is
      weaker than its teacher (it brakes worse after the finish).
  79. Phase 16's survey refined its copies with no overrun penalty (0 per
      metre after the finish) where `train_realism --teacher` had 1: its
      PPO numbers (78 % to 95 % for the X500 on 6 courses, 80 % to 93 % for
      the Iris) are with 0. Found in phase 17, when both came to call
      `teacher.learn` (now 1 for both); not measured again.
  80. The survey's speed with its courses in parallel is not measured on
      the author's computer (in Claude's workspace two courses on two
      workers took the time of one); PPO's courses still go one at a time.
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
      a second with more drones (`HISTORY.md`, section 3, phase 10's table), so more
      drones with fewer steps each could train the same amount sooner. It
      changes the learning recipe: to try with its own measurements, not in
      phase 19.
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
  98. The strongest third of the drawn Iris still crashes on random4: 62 and 68 %
      of it finish after PPO with 384 demonstrators (two seeds; 81.6 and 85.2 %
      of all, 91 % as before phase 20 with one seed); the author's survey, 85.9 %
      against 91.0 %, the only one of its 12 trainings clearly worse than
      before. A reserve that depends on
      the course is to be tried.
  100. The rule for a gate's place in the room (`campo.course`) takes its farthest
      corner in every direction: a gate 2.6 x 1.4 m cannot have its centre under
      1.62 m, though its frame would stand on the floor at 0.8. Cautious and simple
      (phase 8); it shows now that gates are dragged about.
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
- **End of each phase:** its steps, its decisions and the loose ends it closed move to
  `HISTORY.md` (sections 2, 3 and 4); first, every rule in them that still holds is
  written in section 3 here, with no history. Then this document is updated (where it
  stands, roadmap, current state, loose ends), both are handed over to be committed,
  and the copy of this one in the Project is replaced. It should stay readable whole
  at the start of a chat: under 200 kB.
- **Another assistant's work is a proposal**: read, run, measured with this project's
  own scripts, and written again as a step of the plan with its tests.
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
