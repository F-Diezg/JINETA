# Jineta

**A realistic simulator to train drones for indoor flight.** Give it a drone
file and a course file; with nothing tuned by hand it plans a path, teaches a
neural policy to fly it and measures that policy on hundreds of drones it never
flew, each a little different, as real ones are. The policy commands what a
real PX4 autopilot takes from a companion computer (collective thrust and body
rates), so it is meant to move to a real drone.

![64 drawn X500s flying the first course with the learned policy](docs/demo/jineta_demo.gif)

*The X500's policy on 64 of the 256 drawn drones it is measured on: different
masses, thrust, drag, motor lag, latency and PX4 rate loops. 98.8 % of the 256
finish the lap and stop under control after it. The whole video (68 s):
[`docs/demo/jineta_demo.mp4`](docs/demo/jineta_demo.mp4).*

*Jineta* is a working name. It is a student's project (3rd-year aerospace
engineering), built phase by phase with every physics module tested against
known results; [`DESIGN.md`](DESIGN.md) has its conventions, its roadmap and what
is still open, and [`HISTORY.md`](HISTORY.md) every closed phase and decision.

## Windows desktop

Run `python -m estribo` from the environment below, or extract the entire
portable ZIP and open `Jineta.exe`. The app uses the Windows WebView2
Runtime. See [building and checking the portable edition](docs/WINDOWS.md).

In **Course**, build a course as in a game: take gates and obstacles from the
palette, drag them about the room, raise them by their arrows and turn them by
their ring. What is wrong turns red and says why; when nothing is, the teacher's
path is drawn and **Fly** shows 16 different drones trying it, in seconds. **Keys**
lists the shortcuts. New starts from an empty room, a random course or a copy of
the first one.

In **Hangar**, build a drone from parts: a frame, a motor with its propeller, a
battery and what it carries, dragged over its shelves. Its weight, its thrust and
what it needs to hover follow every change, what does not fit says why, and a
propeller too small for its frame is noted. Save it
and **Fly** takes it to the course; **Train** teaches a policy to fly it. New starts
from a drone of 5, 7, 10, 14 or 15 inches. Each part is drawn as the real one, from its
sizes, and the drone looks the same wherever it flies.

In **Library**, compare the real drones that come with Jineta, up to three side by side:
a nano Crazyflie 2.1, a 5 inch racer, Holybro's X500 V2 and NXP's HoverGames, with PX4's X500 and
Iris. Every number says whether its maker published it, somebody measured it or it is estimated
here, and **Sources** where it is from. **Use** makes one the drone to fly and train.

In **Builder**, the same course and the drone are text: edit a copy of the included course and drone or open
your YAML files. Save, check the pair and preview the teacher's path.
**Training** starts one independent job. Choose Custom and request 1 step
for a short check. That runs one full update of 30,720 steps. Watch live,
return to Training to stop at a safe boundary, or open a saved run and
select **Report**. Export keeps the policy's course, drone and realism.

## Try it

Windows, Linux or macOS, Python 3.13, from the repository's folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m taller train courses/first_course.yaml drones/x500.yaml
python -m tribuna runs/X500_first_course
```

`taller train` checks the two files, plans the automatic teacher's path (or
says why it cannot), lets the teacher fly 256 drawn drones, teaches a policy
from it, refines it with reinforcement learning (PPO), measures it on the
same 256 drones and records 64. A warning flags fewer successful stops.
The 64 validation drones used to select the policy are a separate set.

| Budget | Updates | PPO steps |
| --- | ---: | ---: |
| Quick | 24 | 737,280 |
| Standard (default) | 96 | 2,949,120 |
| Extended | 192 | 5,898,240 |

Use `--preset Quick` or `--steps N` for a custom count rounded up to
complete updates. Automatic workers divide 96 and are at most
four: more did not train faster on the author's 8-core computer. The CLI refuses a non-empty destination by default.
`--overwrite` requires a recognised, inactive run. The old run stays
in place until success, then moves to a unique sibling backup. The
desktop creates numbered folders by default. Progress and the saved
comparison are in the run's `jineta/` subdirectory.
`tribuna` then plays it all in 3D: the teacher, the training, the swarm.

Every drone flies at its own pace: the policy is told how much of its thrust
its drone needs to hover (its **hover thrust**), so a strong drone flies faster
than a weak one. `--no-thrust` trains as before, all at the weakest's pace.

The policy it leaves (`runs/X500_first_course/policy.npz`) keeps its world.
Fly it over MAVLink through a stand-in of PX4 made of Jineta, as it would be
flown through PX4 itself (`riendas/SITL.md`: PX4 software-in-the-loop in
WSL2). The stand-in runs in one window; in another, a hover that measures the
drone and then the lap:

```powershell
python -m riendas.standin --agent <policy.npz>          # one window
python -m riendas --agent <policy.npz> --hover          # the other: says the number
python -m riendas --agent <policy.npz> --hover-thrust 0.592
```

## Your drone, your course

```powershell
python -m taller new course courses/warehouse.yaml      # a template to change
python -m taller new drone drones/my_quad.yaml
python -m taller check courses/warehouse.yaml drones/my_quad.yaml
python -m tribuna courses/warehouse.yaml --drone drones/my_quad.yaml
python -m taller train courses/warehouse.yaml drones/my_quad.yaml
```

A **course** is a room, gates to fly through in order and obstacles (boxes,
pillars), in metres. A **drone** is its numbers (mass, inertia, rotors, drag,
motor lag), its landing gear and collision spheres, the parameters of its PX4
rate loop by PX4's own names (or its QGroundControl parameter file), and the
ranges its numbers are drawn from in training: the rules a real flight can be
held to. Every number carries its source. `check` says what the files make,
or what is wrong and where; the preview shows the course, the drone on its
start and the path the teacher would fly, with its lap time, or why the course
is refused.

## Watch a run or inspect a course

```powershell
python -m tribuna courses/first_course.yaml --drone drones/x500.yaml
python -m tribuna runs/X500_first_course --browser
```

The first command opens **Preview** (`#/preview`). The drone stands on its
start. Use **h** to see its collision spheres, **t** for the teacher's
path and **r** to fit the room. These controls are also in the top bar.

The second opens **Run** (`#/run`) in a browser. It can wait for the first
recording while training starts. Press **Space** to pause, use **← / →**
to change recordings or click a chart. The summary counts every lap, even
those below the fold. Use **g** to follow the first drone and **p** to hide
the panels on either screen. Drag to turn the camera and scroll to zoom.

Each window serves one source on this computer. The address selects a
screen within that window. Open another file with `python -m tribuna`.
The compiled viewer is included and works offline.

## How it works

```mermaid
flowchart LR
  C[course file] --> K{taller check}
  D[drone file] --> K
  K --> P[path through the gates<br/>clear by the drone's reach]
  P --> S[schedules from the weakest<br/>to the strongest drawn drone]
  S --> T[teacher: the drone's own<br/>loops, PX4's gains]
  T -->|384 drawn drones| I[policy copies it]
  I --> R[PPO refines it<br/>randomised lab, PX4's rate loop]
  R --> M[measured on 256<br/>drones never flown]
  M --> V[tribuna: watch it]
  M --> X[riendas: fly it<br/>through PX4]
```

- **Physics** (`jineta/core`, `campo`, `jinete`, `escuadron`): a 6-DOF rigid
  body (quaternions, RK4), the ISA atmosphere and wind, a quadrotor with rotor
  and body drag, motor lag and ground effect, landing gear on the floor, a
  collision model of spheres checked along every move. A batch engine flies
  many drones at once (56 times the reference engine's speed at 1 024),
  equal to it to rounding.
- **PX4's rate loop** (`jineta/jinete/px4.py`): its gyro filters, PID and
  allocation as PX4 runs them, checked cycle by cycle against PX4's own flight
  log in software-in-the-loop (equal to float32 rounding). The policy is
  trained over it, with the sensors' noise (motion capture and IMU, an onboard
  estimate) and latency.
- **The automatic teacher** (`jineta/picadero/plan.py`, `schedule.py`,
  `teacher.py`): a smooth path through the gates' centres, repaired or refused
  by name; timed for each drone by its thrust, 17.5 % of it kept to correct with,
  and never slower than the weakest drone the drone file's ranges allow (thrust,
  tilt, drag, how fast it can tilt); flown with the drone's own loops; coming
  to rest after the finish.
- **The hangar** (`jineta/guarnes`): a drone's mass, centre and inertia from its parts,
  its thrust from the bench tests its motor's maker published, its largest speed on
  a battery that sags, and gains for PX4's rate loop with a gain margin of 3 and a
  phase margin of 50 degrees, checked by running that loop until it breaks. Every
  part says where its numbers come from and which are estimated.
- **Learning** (`jineta/doma`): PPO written in NumPy in this project (neural
  networks with backpropagation by hand, no PyTorch), checked against the
  optimal regulator of a double integrator.
- **The viewer** (`tribuna`) draws the X500 and Iris with their 3D models
  from PX4's and RotorS's Gazebo repositories, and the drones built in the hangar from their
  parts (`tribuna/app/src/parts/`). Other shapes use the geometry in the
  recording. React and Mantine show the controls and lap list, Recharts
  plots the training log and react-three-fiber draws the scene with
  three.js. `python -m examples.demo` filmed the video above.
- **Towards the real drone** (`riendas`): the policy flies from its
  autopilot's estimate over MAVLink (offboard mode, thrust normalised as PX4's
  allocation means it, safety checks), against PX4 SITL or the stand-in. It
  measures the drone's hover thrust before the lap, within 0.2 % of PX4's own
  estimate in SITL, which PX4 does not send.

## Results

All with the drone's randomised lab over PX4's rate loop and the stop after
the finish, on 256 drawn drones the policy never flew (seed 12345), trained on
the author's computer. The policies are in `policies/`, each with its world.
They give the same numbers in Claude's workspace.

| Drone, course | Teacher | Policy |
|---|---|---|
| **Each drone at its own pace** | | |
| X500, first course (`thrust_x500_first.npz`, 2.95 M steps) | 97.7 %, 6.47 s | **98.8 %, 6.12 s**, never closer than 13.7 cm |
| Iris, first course (`thrust_iris_first.npz`, 2.95 M) | 99.6 %, 5.76 s | **100 %, 5.68 s**, never closer than 17.8 cm |
| **All at the weakest drone's pace** (`--no-thrust`, the demo's) | | |
| X500, first course (`teacher_x500_first.npz`, 2.95 M steps) | 97.3 %, 6.84 s | 98.8 %, 6.83 s, never closer than 13.7 cm |
| X500, a random course (`teacher_x500_random.npz`, 0.74 M) | 98.0 %, 7.62 s | 97.7 %, 7.63 s |
| Iris, first course (`teacher_iris_first.npz`, 0.74 M) | 93.8 %, 5.92 s | 96.9 %, 5.92 s |

Drones built in the hangar, with nothing tuned for them (first course, a Quick
training of each, 0.74 M steps, seed 0, in Claude's workspace):

| Drone | Thrust / weight | Teacher | Policy |
|---|---|---|---|
| 5 inch, 0.58 kg | 9.9 | 100 %, 5.00 s | 100 %, 4.98 s |
| 7 inch, 1.34 kg | 6.5 | 100 %, 5.28 s | 100 %, 5.19 s |
| 10 inch, 1.75 kg | 3.1 | 99.6 %, 6.70 s | 100 %, 6.65 s |
| 14 inch, 2.49 kg | 3.3 | 100 %, 6.36 s | 100 %, 6.30 s |
| 15 inch, 3.24 kg | 2.8 | 97.7 %, 6.81 s | 96.5 %, 6.77 s |

The library's real drones, the same way (`python -m taller library` compares them; the
random courses are six, their mean with the teacher):

| Drone | Thrust / weight | Teacher | Random courses | Policy |
|---|---|---|---|---|
| Crazyflie 2.1, 27 g | 2.1 | 100 %, 5.17 s | 99 % | 100 %, 5.13 s |
| TII racer, 0.87 kg | 6.7 | 100 %, 4.92 s | 97 % | 100 %, 4.87 s |
| Holybro X500 V2, 1.58 kg | 3.4 | 100 %, 6.63 s | 96 % | 99.2 %, 6.56 s |
| HoverGames, 2.24 kg | 2.9 | 100 %, 6.71 s | 98 % | 100 %, 6.65 s |

On 1024 drawn drones, 99.4 % of the X500s finish in 6.12 s knowing their
thrust and 99.2 % in 6.81 s without it; the strongest third takes 5.61 s
against 6.57 s (`python -m examples.thrust_report`). Through PX4 itself, in
simulation (SITL), that policy finished and stopped 9 laps of 9 with a light, a
nominal and a heavy X500.

On 21 courses (the first and 20 random ones nobody tuned anything for), the
teacher finishes 93 % of the X500s and 89 % of the Iris on average. PPO, run on
6 of them for a few minutes each, leaves 96.0 % of the X500s in 6.39 s (94.3 % in
6.83 s all at the weakest's pace) and 93.9 % of the Iris in 5.78 s (91.2 % in 5.96
s). The hardest courses fail the teacher in a third of the drones or more, and the
policies in one of seven. The earlier milestone: with the ideal Iris (no
lab), phase 11's policy flew the first course in 3.23 s against 6.77 s for a
classical controller with the same limits.

## Limits

- **No real drone has flown it yet.** The X500's numbers are PX4's Gazebo
  model's, not a measured X500 (`riendas/FIRST_FLIGHTS.md` says how to
  measure one and fly it safely).
- **A drone from the hangar is an estimate until it is measured.** Its thrust is the
  maker's, but how fast its motors answer and part of its inertia are worked out from
  sizes and masses, and its PX4 gains have never flown.
- **An agile drone does not fly as one yet.** The racer has more than six times its weight in
  thrust, but leans 37 degrees at most: leaning more, it is faster and the teacher does not
  follow its path.
- **The drone's thrust has to be measured well.** 5 % wrong costs the X500's
  policy up to 1 drone in 50, 10 % up to 1 in 8, and policies of other seeds up
  to 1 in 3. A real battery sags during the lap: how much is not known yet.
- **The same training with another seed is about a point safer or less safe**
  (loose end 94), and the weakest drones have almost no thrust to correct with.
- **One policy per course.** A new course is trained again (minutes); a policy
  for any course needs far more training than this (loose end 40).
- Training repeats exactly only on the same computer (rounding), the ceiling
  effect is not modelled, and the course checks and margins are choices
  (`DESIGN.md`, section 7).

## Layout

```
jineta/core/      physics engine: integrators, rigid body, quaternions,
                  strict reading of the files users write
jineta/campo/     environment: atmosphere, wind, the indoor world (room,
                  obstacles, gates, collisions, referee, course files)
jineta/jinete/    vehicles: multirotor (motor lag, ground effect), fixed wing,
                  their autopilots, PX4's rate loop, profiles
jineta/atalaya/   estimation: Kalman filter, sensors and the onboard estimate
jineta/escuadron/ batch engine: many drones at once, checked against the above
jineta/guarnes/   the hangar: a drone's numbers from its parts, the catalogue,
                  PX4's gains for it
jineta/doma/      learning: neural network, Gaussian policy, PPO (NumPy)
jineta/picadero/  training: environment, classical baseline, the automatic
                  teacher (path, schedule, controller, recipe), training and
                  evaluation, realism, drone files, recordings
tribuna/          viewer sources (app/), compiled page (web/), drone models,
                  local server and film
estribo/          desktop window, YAML files, training process and reports
tools/            portable build, worker benchmark and 3D model conversion
riendas/          from a policy to PX4: pilot, MAVLink offboard, stand-in,
                  SITL guide, PX4's logs
taller/           the builder: files checked and started, `taller train`, the library
courses/, drones/ course and drone files (YAML)
policies/         trained policies (.npz), each with its world
examples/         runnable scripts (python -m examples.<name>)
tests/            simulator, desktop and browser tests
docs/demo/        the demo video and its loop
```

Conventions: SI units, NED axes (x North, y East, z down), quaternions
`[w, x, y, z]` from body to NED, body axes forward-right-down; vehicles are
data, every number with its source.

<details>
<summary>Every example, and how each number above was measured</summary>

```powershell
pytest -n auto                                     # the tests
python -m examples.iris_course                     # the Iris flies the first course
python -m examples.baseline_course                 # the classical baseline, 6.77 s
python -m examples.policy_course                   # phase 11's policy, 3.23 s
python -m examples.train_course                    # train it from scratch
python -m examples.train_realism --drone drones/x500.yaml --px4-loop --teacher --refine 2949120 --drones 96 --workers 4 --out runs/x500_teacher
python -m examples.teacher_survey --courses 20 --train 6 --workers 8   # the 21 courses
python -m examples.thrust_report policies/thrust_x500_first.npz  # a policy that knows its thrust against one that does not
python -m examples.sensitivity --agent policies/teacher_x500_first.npz # which drones it fails
python -m examples.record_agent policies/teacher_x500_first.npz        # record any agent ...
python -m tribuna runs/replays/teacher_x500_first                      # ... and watch it
python -m examples.demo --out docs/demo            # the video (needs Playwright and ffmpeg)
python -m riendas.sih                              # PX4 SITL set up as the drone (WSL2)
```

`--workers` spreads a training over cores (on Windows first
`$env:OPENBLAS_NUM_THREADS = 1`). Every training records its evaluations'
laps: `python -m tribuna <its folder>` shows it learning, live or afterwards
(keys in the window: space, arrows, Home/End, l/k, c, g, h, t, r, p).
</details>

<details>
<summary>Changing the viewer</summary>

Only editing and rebuilding the page needs Node.js (LTS, 22.12 or newer).
From the repository root, install the locked packages once and again when
the lockfile changes. Rebuild after each edit.

```powershell
npm --prefix tribuna/app ci
npm --prefix tribuna/app run build
python -m pytest tests/test_tribuna_app.py tests/test_tribuna_web.py
```

Commit the sources and the generated files in `tribuna/web/` together.
The tests compare the build record with the sources. The browser tests
also need Playwright and a local Chrome, Chromium or Edge executable.
</details>

## Roadmap

| Phase | Content |
|---|---|
| 1–6c | Physics engine: integrators, rigid body, atmosphere, quadrotor and fixed wing with their autopilots, Kalman filter ✅ |
| 7–10 | The indoor world, a batch engine, the training environment and a classical baseline ✅ |
| 11 | MVP: the Iris learns the course (3.23 s against 6.77 s) ✅ |
| 12–13 | Realism for a real drone; a 3D viewer of recorded flights ✅ |
| 14–14b | Towards PX4: offboard interface, SITL, PX4's rate loop in training ✅ |
| 15–15b | Any user's drone and course; the X500 learns from a teacher ✅ |
| 16 | The automatic teacher: any drone, any course, no hand tuning ✅ |
| 17 | `taller train`, the demo and this README ✅ |
| 18 | New viewer, X500 and Iris models, Run and Preview screens ✅ |
| 19 | Windows app with a native menu and training from the window ✅ |
| 20 | The drone's thrust as an input: each drone at its own pace ✅ |
| 21 | A course editor in 3D: build it with the mouse, see it checked and flown ✅ |
| 22 | The hangar: a drone built from parts, ready to fly and train ✅ |
| 22b | Parts that look like what they are, wherever a drone is drawn ✅ |
| 22c | Loose ends: a steadier X500, drones that stop, frames as their makers draw them ✅ |
| 23 | A library of real drones, compared, with the origin of every number ✅ |
| 24 | The first real drone |

## License

Jineta is MIT licensed. See [LICENSE](LICENSE) and the viewer's
[third-party licences](tribuna/web/LICENSES.txt). The
[model catalogue](tribuna/models/models.json) records the source and
licence information for each drone. See the [X500 licence](tribuna/models/LICENSE-x500.txt)
and the [Iris licences](tribuna/models/LICENSE-iris.txt).
The hangar's battery model is adapted from Setuav Studio (MIT; see
[its notice](jineta/guarnes/LICENSE-setuav.txt)).
