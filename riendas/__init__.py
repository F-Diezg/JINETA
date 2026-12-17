"""Riendas: from a trained policy to a real autopilot (phase 14).

The *riendas* are the reins, how the rider tells the horse what to do. This
package sits outside `jineta/`, like `tribuna`: it takes a policy trained in
the simulator and flies it through the interface a real PX4 autopilot accepts
from a companion computer (collective thrust and body rates, in offboard
mode), first against a stand-in of PX4 made of Jineta, then against PX4
itself in software-in-the-loop.

    thrust.py    PX4's view of thrust: the normalised thrust (0..1) it takes,
                 its control allocation, its model of a motor's thrust
    observation.py  what the policy sees, for one drone, as in training
    pilot.py     the policy flying one drone from samples of its state: the
                 lap judged, safety, the commands for PX4, a recorded lap
    mavlink.py   PX4 over MAVLink (pymavlink): its estimate in, the pilot's
                 commands out, offboard mode, arming, the end of a lap
    standin.py   Jineta playing PX4 on the other end of the link (python -m
                 riendas.standin), to fly the whole loop without PX4
    __main__.py  python -m riendas: a policy flown through PX4, recorded

Dependency rule: riendas imports jineta; nothing in jineta (or tribuna)
imports riendas. Only mavlink.py (and what uses it) needs pymavlink.
"""
