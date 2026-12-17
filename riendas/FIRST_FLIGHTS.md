# First flights of a policy on a real drone: a protocol

There is no real drone yet (phase 14). This is what has to be true, and done,
before a policy trained in Jineta flies one; each step only after the one
before it worked.

## Before the drone flies

1. **Its profile.** Mass weighed with its battery; inertia from a bifilar or
   trifilar pendulum; the rotors' thrust and torque against speed on a thrust
   stand; the motors' lag from a step on that stand; the hitbox from its
   drawing. Each number with its source, as the Iris's.
2. **PX4 as on the drone.** Its parameters (rate-loop gains, allocation,
   THR_MDL_FAC from the thrust stand, MPC_THR_HOVER from a hover) set in SITL
   too, and `python -m riendas.steps` through both: the same step responses,
   or the difference known.
3. **A policy trained for it**: its profile, its measured latency and rate
   loop, ranges drawn around its measured numbers (loose ends 45, 46). It
   must fly the course through PX4 SITL set up as the drone, many laps.
4. **The room.** Its frame is the motion-capture frame; the course file
   measured in it (gates, obstacles, walls); the capture streamed to PX4
   (EKF2 with external vision) and its delay measured.

## On the day

1. A net or a cage around the course, nobody inside it; a person on a radio
   with a switch that takes control back (PX4 leaves offboard mode for
   Position or Hold) and a kill switch; the battery full.
2. Hover by hand (Position mode) at 1 m: the estimate steady, PX4's hover
   thrust settled.
3. `python -m riendas.steps` on the drone, small steps (0.5 rad/s), compared
   with SITL.
4. The policy at a slower course: gates wide, room around them, lap time
   limit short; then the real course.
5. Every flight recorded (`python -m riendas` writes the lap; PX4 its log) and
   looked at in `tribuna` before the next.

Stop at the first thing that does not match SITL, and find why there.
