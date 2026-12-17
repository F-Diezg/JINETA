"""What the policy sees, outside the training environment.

The observation has been a pure function since phase 10:
`picadero.spaces.Observer` builds it from states in the rigid body's layout
(13 numbers, NED, quaternion BODY -> NED, body rates), each drone's next gate
and its previous action. `CourseEnv` calls it on its whole batch, with the true
states or the onboard estimates; a pilot flying one drone calls it on one row
(`observe`), with whatever estimate its autopilot gives.

What has to agree with the training is how the observer is set up and what
the policy is handed:
  - the gates looked ahead: `lookahead`, 2 in every training so far (an
    agent's info does not record it);
  - the nearest surfaces: `nearest` in the agent's info (0: none);
  - the finish flag: `stop` in the agent's info (phase 11's agents predate
    it: no flag);
  - float32, as the environment hands its observations to the policy (the
    same numbers, not just close ones).
`observer_for` builds the observer from the agent with the environment's own
`course_observer`, and checks that its size is the size the agent was trained
on.
"""

import numpy as np
import numpy.typing as npt

from jineta.campo.course import Course
from jineta.doma.policy import Agent
from jineta.picadero.spaces import Observer, course_observer

# The gates ahead every training so far has used (CourseEnv's default).
DEFAULT_LOOKAHEAD = 2

# Agents trained on many random courses say so in their info's "course".
RANDOM_COURSES = "random"


def observer_for(
    course: Course, agent: Agent, lookahead: int = DEFAULT_LOOKAHEAD
) -> Observer:
    """The observer an agent was trained with, for a course: its nearest
    surfaces and finish flag from its info. Raises ValueError if the observer's
    size is not the agent's, or if the agent was trained on another named
    course (agents of random courses fly any)."""
    trained_on = agent.info.get("course")
    if trained_on not in (None, RANDOM_COURSES, course.name):
        raise ValueError(
            f"the agent was trained on {trained_on!r}, not on {course.name!r}"
        )
    observer = course_observer(
        course,
        lookahead,
        int(agent.info.get("nearest", 0)),
        bool(agent.info.get("stop", False)),
    )
    if observer.size != agent.normalizer.size:
        raise ValueError(
            f"the agent sees {agent.normalizer.size} numbers, this observer "
            f"{observer.size}: another lookahead, nearest or stop flag"
        )
    return observer


def observe(
    observer: Observer,
    state: npt.ArrayLike,
    next_gate: int,
    previous_action: npt.ArrayLike,
) -> np.ndarray:
    """One drone's observation (size,) float32, as the environment hands it
    to the policy: from its state (at least the rigid body's 13 numbers), its
    next gate (-1 after the finish) and its previous action (4,)."""
    states = np.asarray(state, dtype=float)[None, :13]
    actions = np.asarray(previous_action, dtype=float)[None, :]
    return observer(states, np.array([next_gate]), actions)[0].astype(np.float32)
