# Jineta

A realistic simulator to **train drones for indoor flight**: a 6-DOF physics engine,
indoor environments and a training loop in which a drone learns its task with
reinforcement learning, so that what it learns can later be flown by the real
vehicle.

*Jineta* is a working name.

> **Status: phase 16 done — the automatic teacher.** The MVP (phase 11): the
> Iris learned the first course with reinforcement learning (PPO, written in
> NumPy in this project) in **3.23 s against 6.77 s** for a classical
> controller with the same limits. Phase 12 added what separates a simulator
> from a real room; phase 13 a 3D viewer that shows a policy learn. Phase 14
> flies a trained policy through the interface a real PX4 autopilot takes
> from a companion computer (`riendas`: MAVLink offboard, collective thrust
> and body rates), against a stand-in of PX4 made of Jineta and against PX4
> itself in software-in-the-loop. Phase 14b put PX4's own rate loop into
> Jineta (checked cycle by cycle against PX4's flight log) and trained over
> it: the first such policy crosses PX4 SITL's gates on Jineta's schedule
> (three of four; phase 11's crossed none). Phase 15 opened it to anyone's
> drones and courses: drone files (`drones/`: a profile, its PX4 parameters
> and its ranges, every number with its source), checked course files, agents
> that keep the world they were trained in, `python -m taller` to check and
> start files and a 3D preview. Phase 15b: the X500, which did not learn its
> randomised lab from the Iris's policy, flies all its drawn drones as a copy
> of the classical controller slowed down (8.65 s). Phase 16: an automatic
> teacher, planned from the drone's and the course's files with nothing tuned
> by hand, starts any drone on any course; the X500's policy flies 97 % of
> its drawn drones on the first course in 6.79 s. See [`DESIGN.md`](DESIGN.md)
> for the roadmap and the decision log (1328 tests).

## The goal

**MVP — a drone that learns a course.** A quadrotor (the Iris profile from PX4's
simulator) learns to fly an indoor obstacle course in the shortest possible time:
cross a sequence of gates in order without touching a wall, an obstacle or the
floor. Its lap time is compared with a classical controller flying the same
course. The policy commands what a real PX4 autopilot accepts from a companion
computer — collective thrust and body rates — so it is meant to move to a real
drone, not only to live in the simulator.

**Final goal — your environment, your drone.** Any user describes the environment
(a racing course, a warehouse, an inspection route) and the drone profile (mass,
inertia, rotors, limits) they need, and trains a drone for their purpose. Since
phase 15 both are files anyone can write and check (`courses/`, `drones/`).

## What works today

| Part | What it does |
|---|---|
| Rigid body | 13-state 6-DOF dynamics (NED position and velocity, quaternion attitude, body rates), fixed-step RK4 |
| Environment | ISA atmosphere 0–20 km; wind models (uniform, profile, boundary layer, gusts) |
| Quadrotor | Iris profile from PX4 SITL: rotors, mixer, rotor and body drag, density scaling; the Holybro X500 from PX4's Gazebo model, written only as a drone file |
| Quadrotor autopilot | Cascaded velocity → attitude → rate control at 100 Hz, PX4-like gains |
| Fixed wing | Aerodynamic coefficients, electric propeller, trim, dynamic modes, autopilot |
| Estimation | Linear Kalman filter (constant-velocity model, consistency by NEES) |
| Indoor world | Room, boxes and pillars by signed distance; rectangular and round gates |
| Ground and take-off | Landing gear on the floor (spring-damper with friction); the autopilot's landed state, take-off and landing detection |
| Collisions | The drone as spheres (13 for the Iris) against walls, ceiling, obstacles and gate frames, at every sample and along the moves between samples (no graze or thin wall slips through); the gear against the floor after take-off |
| Courses | Strict YAML course files, checked for frames clear of everything and a clear way through every gate, and for a drone fitting them; a referee for gates in order, lap time, crash or time limit |
| Drones | Strict YAML drone files (`drones/`): physical numbers, landing gear and hitbox, the parameters of PX4's rate loop by PX4's names (or the drone's own QGroundControl parameter file, checked against its rotors) and the ranges its numbers are drawn from, every section with its source; every agent keeps the course, drone and realism it was trained in, and is flown again in them |
| The builder (`taller`) | `python -m taller check` reads course and drone files as a training does and says what they make or what is wrong and where; `new` writes a template; `python -m tribuna <course.yaml> --drone <drone.yaml>` shows them in 3D before anything flies |
| Batch engine | Many drones of one profile on one course at once (NumPy arrays; each drone may have its own numbers): dynamics, ground contact, the whole autopilot, collisions and referee, each drone on its own lap clock and reset on its own; equal to the reference engine to rounding, ~56× its speed at 1 024 drones (~580× real time on one core) |
| Training environment | n drones learning a course at once, with the shape of Gymnasium's interface (`reset`, `step`): actions are collective thrust and body rates at 50 Hz through the rate loop (as PX4 accepts them), observations in body axes (velocity, attitude, rates, the next two gates, the last action), reward for progress, gates and crashes; each drone's episode ends and restarts on its own |
| Classical baseline | The velocity autopilot following a planned path through the gates (pure pursuit, corner speed plan), its settings swept in the batch for the fastest robust lap: 6.77 s on the first course, the time a policy has to beat |
| Learning | PPO in NumPy (`jineta/doma`): neural networks with backpropagation by hand, a Gaussian policy, GAE; checked against the optimal regulator (LQR) of a double integrator. An adapter makes the environment a Gymnasium `Env` / `VectorEnv` |
| Realism | Each effect can be switched on: motor lag (rotor speeds in the state), ground effect, sensors (motion capture, IMU) and an onboard estimate, latency, drones drawn anew every episode (each equal to the reference engine with its own numbers), a stop under control after the finish; training spread over several processes |
| Towards PX4 (`riendas`) | A trained policy flies one drone from its autopilot's estimate: the lap judged by Jineta's referee, safety (tilt, silence), PX4's normalised thrust read in its source; MAVLink offboard with pymavlink (estimate in, setpoints out, offboard mode, arming, Hold/Land/kill at the end); a stand-in of PX4 made of Jineta, which can play the training's world (PX4's rate loop, sensors, latency); PX4 SITL with SIH set up as the Iris (`riendas/SITL.md`); rate-loop step responses through either; PX4's own log of its rate loop read back |
| PX4's rate loop | PX4's multirotor rate loop as PX4 runs it (gyro filters, PID, yaw filter, allocation with its desaturation; PX4's parameter names), equal to PX4's own log in SITL to float32 rounding; trained over (each drawn drone with its own K), with narrowed ranges that are rules of the real flights; which drawn numbers a policy fails (`examples.sensitivity`) |
| Recordings and viewer | Every training keeps its evaluations' laps (JSON, with the agent that flew them); `tribuna`, a separate package, shows them in 3D (a web page drawn with three.js, in a pywebview window or the browser): the course, the drones with their attitude and shadows, their paths, crashes, the earlier laps as fading trails, charts of how the episodes ended and of the lap time; live while a training runs |
| The learned pilot | The Iris flies the first course in 3.23 s (`policies/first_course.npz`): in half the baseline's time, never closer than 13 cm to anything, every one of its laps with exploration noise finishes. Random courses (gates and obstacles) to train on and to measure on; the policy can see the nearest walls and obstacles |

Every physics module is tested against known results: closed-form motion,
published reference values, exact discrete solutions of the control loops.

## Run it

Windows, Python 3.13, from the repo root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -n auto
python -m examples.iris_course
python -m examples.batch_course
python -m examples.env_random
python -m examples.baseline_course
python -m examples.policy_course
python -m examples.train_course
python -m examples.realism_policy
python -m examples.train_realism --workers 8
python -m examples.train_realism --px4-loop --start policies/first_course.npz --no-stop --warmup 10e6 --refine 20e6 --workers 8 --drones 1024
python -m examples.sensitivity --agent policies/px4_course.npz --px4-loop
python -m tribuna runs/first_course # in another window, while train_course runs
python -m examples.record_agent     # record any agent (here phase 11's) ...
python -m tribuna runs/replays/first_course   # ... and watch it
python -m riendas.standin           # Jineta playing PX4 (one window) ...
python -m riendas                   # ... a policy flown through it (another)
python -m riendas.standin --agent policies/px4_course.npz   # the training's world ...
python -m riendas --agent policies/px4_course.npz           # ... and its policy
python -m taller new course courses/mine.yaml               # the builder: a course ...
python -m taller check courses/mine.yaml drones/x500.yaml   # ... checked with a drone
python -m tribuna courses/mine.yaml --drone drones/x500.yaml  # ... and seen
python -m examples.train_realism --drone drones/x500.yaml --px4-loop --teacher --refine 737280 --drones 96 --out runs/x500_teacher
python -m examples.sensitivity --agent runs/x500_teacher/margin/best.npz
python -m examples.teacher_survey --courses 20 --train 6   # the teacher on random courses
```

A new drone starts from a teacher, not from another drone's policy
(`--teacher`, phase 16). The teacher is planned from the files alone: a
smooth path through the gates' centres, clear of everything by the drone's
reach (or the course is refused, saying what is in the way); timed for the
weakest drone its file's ranges draw (thrust, tilt, drag, how fast it can
tilt); flown with the drone's own loops and PX4's position gains; brought to
rest after the finish. A policy copies it from 96 drawn drones, then PPO
refines it. The X500 on the first course, in 2-3 minutes: 97.3 % of 256
drawn drones it never saw in 6.79 s (8.65 s from the slow teacher of phase
15b), 92.2 % in 6.74 s when it must also stop. On ten random courses it was
not designed on, the teacher finishes 95 % or more of the drawn drones on 8
of 11 courses with the X500 and 5 of 11 with the Iris; how far PPO takes
them is the next measure.

With PX4 SITL in WSL2 (`riendas/SITL.md`): `python -m riendas.sih` once
(`--drone drones/<file>.yaml` for another drone),
then `python -m riendas --align`; `python -m riendas.steps` measures the rate
loop under a policy. `pip install -r requirements.txt` brings pymavlink.

The examples in `examples/` show the engine at work (projectile with drag, the
intermediate-axis instability, a body in wind, the Iris accelerating to 10 m/s and
stopping) and the Iris flying the first course (`courses/first_course.yaml`): it
takes off, flies through the four gates and finishes in 8.81 s. `batch_course`
flies several Iris at different speeds at once and measures the batch engine's
speed against the number of drones; `benchmark` times the reference engine.
`env_random` flies the training environment with random actions (what the first
minutes of training look like) and measures its speed; `baseline_course` sweeps
the classical baseline's settings and draws its best lap of the first course.
`policy_course` flies the trained policy and draws its lap next to the
baseline's; `train_course` trains one from scratch (two stages, ~30 M steps:
about 45-75 minutes on one core), and `train_random` trains on random courses and
compares the result with the baseline on courses it never saw. `realism_policy`
flies a policy with each effect of a real lab; `train_realism` trains in the
randomised lab, over PX4's rate loop with `--px4-loop`; `sensitivity` says
which drawn drones a policy fails (`--workers` spreads any training over
several cores; `parallel_speed` measures it). Every training records its
evaluations' laps: `python -m tribuna <its folder>` shows the policy learning in 3D, live or
afterwards (keys in the window: space, arrows, Home/End, l/k, c, g, h, r, p;
`--browser` opens it in the web browser);
`record_agent` flies and records any saved agent. Every training example takes
`--drone` (a drone file) and, but `train_random`, `--course`; an agent keeps
them, and whatever flies it again (the examples, `riendas`, the stand-in with
`--agent`) flies it on them.

## Layout

```
jineta/core/      physics engine: integrators, rigid body, quaternions, run loop,
                  strict reading of the files users write
jineta/campo/     environment: atmosphere, wind, indoor world (room, obstacles,
                  gates, collisions, referee, course files)
jineta/jinete/    vehicles: multirotor (motor lag, ground effect), fixed wing,
                  their autopilots, PX4's rate loop, profiles
jineta/atalaya/   estimation: Kalman filter, sensors and the onboard estimate
jineta/escuadron/ batch engine: many drones at once, checked against the above
jineta/doma/      learning: neural network, Gaussian policy, PPO (NumPy)
jineta/picadero/  training layer: environment (action, observation, reward),
                  classical baseline, Gymnasium adapter, training and
                  evaluation, random courses, realism and randomisation,
                  stop after the finish, several processes, recordings,
                  drone files, a drone's PX4 parameters, an agent's world
tribuna/          the 3D viewer of recorded flights (a three.js page and the
                  server it asks) and of a course and a drone before they
                  fly; reads, never simulates
riendas/          from a trained policy to PX4: pilot, MAVLink offboard, a
                  stand-in of PX4, SIH set-up, SITL guide, PX4's logs
taller/           the builder: course and drone files checked and started
policies/         trained policies (.npz)
tests/            tests against analytic and published results
examples/         runnable scripts
courses/          course files (YAML)
drones/           drone files (YAML): iris.yaml (the template), x500.yaml
```

## Conventions

SI units, NED frame (x North, y East, z Down), quaternions `[w, x, y, z]` from body
to NED, body axes forward-right-down. Vehicles are data (one frozen profile per
vehicle, or a drone file, every number with its source). Details in [`DESIGN.md`](DESIGN.md).

## Roadmap

| Phase | Content |
|---|---|
| 1–6c | Physics engine ✅ |
| 7 | Project goal, new README and design ✅ |
| 8 | Indoor world: room, gates, obstacles, collisions; course files ✅ |
| 9 | Fast batch engine (many drones at once) ✅ |
| 10 | Training environment + classical baseline ✅ |
| 11 | **MVP:** the Iris learns the course ✅ |
| 12 | Realism for the real drone ✅ |
| 13 | 3D viewer of recorded flights ✅ |
| 14 | Towards the real drone: PX4 SITL, offboard interface ✅ (the profile waits for a drone) |
| 14b | PX4's rate loop in training, narrowed ranges ✅ |
| 15 | Environment and profile builder ✅ |
| 15b | The X500 learns from a classical teacher ✅ |
| 16 | The automatic teacher: any drone, any course, no hand tuning ✅ |
| 17 | Final README and demo |

## License

MIT — see [`LICENSE`](LICENSE).
