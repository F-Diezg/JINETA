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
   loop, ranges drawn around its measured numbers (loose ends 45, 46). The
   rate loop is PX4's (`jineta.jinete.px4`, phase 14b) with the drone's own
   parameters read from its PX4 (`PX4RateParams`: MC_*RATE_*, MC_*_INT_LIM,
   MC_YAW_TQ_CUTOFF, IMU_GYRO_CUTOFF, IMU_DGYRO_CUTOFF, THR_MDL_FAC), not
   PX4's defaults. It must fly the course through PX4 SITL set up as the
   drone, many laps, and through the stand-in with everything on
   (`python -m riendas.standin --lab --px4-loop`).
4. **The room.** Its frame is the motion-capture frame; the course file
   measured in it (gates, obstacles, walls); the capture streamed to PX4
   (EKF2 with external vision) and its delay measured.

## On the day

1. A net or a cage around the course, nobody inside it; a person on a radio
   with a switch that takes control back (PX4 leaves offboard mode for
   Position or Hold) and a kill switch; the battery full.
2. The rules the training's ranges assume (`randomization.NARROWED`): the
   drone weighs within 5 % of its profile (nothing added since it was
   weighed); the battery stays above 0.9 of its full voltage under load
   (~3.8 V a cell for a LiPo; land and swap it below); the chain from the
   estimate to PX4's rate loop is measured, and under 30 ms. A drone outside
   them is not one the policy was trained for.
3. Hover by hand (Position mode) at 1 m: the estimate steady, PX4's hover
   thrust settled.
   Then, for a policy that flies by its drone's thrust (phase 20):
   `python -m riendas --agent <policy.npz> --hover`. It climbs to 1.5 m above the
   start, hovers, lands and says the hover thrust and the command that flies the
   lap with it. Compare it with PX4's own in the flight log
   (`hover_thrust_estimate`): in SITL they agree within 0.2 %. Measure again with
   every battery, and just before the lap: told 5 % wrong, the X500's policy
   (`policies/thrust_x500_first.npz`) loses up to 1 drone in 50, 10 % wrong 1 in
   8; other policies of the same recipe lost up to 1 in 10 and 1 in 3. Put the
   drone back on the start: it lands within centimetres, not on the spot.
4. `python -m riendas.steps` on the drone, small steps (0.5 rad/s), compared
   with SITL.
5. The policy at a slower course: gates wide, room around them, lap time
   limit short; then the real course.
6. Every flight recorded (`python -m riendas` writes the lap; PX4 its log) and
   looked at in `tribuna` before the next.

Stop at the first thing that does not match SITL, and find why there.
