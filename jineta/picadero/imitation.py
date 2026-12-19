"""Start a policy by imitating the classical path follower (phase 15b).

Imitation (behaviour cloning): instead of finding by trial and error how to
fly, a new policy first copies a teacher. The teacher, the path follower of
`picadero.baseline`, flies drones of the target lab through the same interface
as a policy (`BaselineAgent`, reading the onboard estimate); its commands and
the observations a policy would get are collected, and the policy's network is
fitted to give the teacher's command for each observation (least squares, with
Adam). PPO then starts from a policy that already flies and only refines it.

Two details make the copy fly on its own. The commands sent during collection
carry noise, so the drones leave the teacher's path a little and the teacher
shows how to come back to it (the fitted targets are the clean commands). And
the observation normaliser (the mean and spread each input is scaled by) is
fitted on the demonstrations and kept fixed while PPO refines the policy
(`PPOSettings.freeze_normalizer`): moved under a trained network, it changes
what the network sees.

The path follower has no stopping manoeuvre, so it demonstrates laps that end
at the last gate (`CourseEnv(stop=None)`).
"""

import numpy as np

from jineta.doma.network import Adam
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.baseline import BaselineAgent, BaselineSettings
from jineta.picadero.env import CourseEnv

# The teacher for the X500 on the first course: the path follower slowed down.
# Measured in the X500's randomised lab over PX4's rate loop (256 drawn drones,
# seeds 12345 and 45678, no stop): 254/256 and 256/256 finish, in 8.62 s on
# average. The settings that `train_realism` measures the Iris with (5 m/s,
# 8 m/s^2 in corners, 5 m/s^2 braking) finish 18 % of the same drones: at that
# speed the weakest drawn X500s cannot hold their height in the turns.
TEACHER = BaselineSettings(
    cruise=3.0, lateral_accel=5.0, braking_accel=4.0, lookahead=3.0, approach=2.0
)


def fit_actions(
    observations: np.ndarray,
    actions: np.ndarray,
    rng: np.random.Generator,
    epochs: int = 25,
    hidden: tuple[int, ...] = (64, 64),
    log_std: float = -0.5,
) -> Agent:
    """A new agent whose mean action fits `actions` (k, m) for `observations`
    (k, d): the normaliser is fitted on the observations, then the network by
    least squares (minibatches of 512, Adam, its step falling from 3e-3 to 0
    over the epochs). `log_std` is the spread PPO will start exploring with."""
    if observations.ndim != 2 or actions.ndim != 2:
        raise ValueError("observations and actions must be (k, d) and (k, m)")
    if len(observations) != len(actions) or len(observations) < 2:
        raise ValueError("one action per observation, at least two")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    agent = Agent.create(
        observations.shape[1], actions.shape[1], hidden, rng, log_std=log_std
    )
    agent.normalizer.update(observations)
    inputs = agent.normalizer(observations)
    model = agent.policy.network
    optimizer = Adam(model.parameters)
    batch = 512
    for epoch in range(epochs):
        optimizer.learning_rate = 0.003 * (1.0 - epoch / epochs)
        order = rng.permutation(len(inputs))
        for start in range(0, len(inputs), batch):
            rows = order[start : start + batch]
            prediction, cache = model.forward(inputs[rows])
            # The gradient of half the mean squared error.
            gradient = (prediction - actions[rows]) / len(rows)
            optimizer.step(model.backward(cache, gradient))
    return agent


def imitate_baseline(
    env: CourseEnv,
    settings: BaselineSettings = TEACHER,
    seed: int = 0,
    steps: int = 550,
    epochs: int = 25,
    noise: float = 0.06,
) -> Agent:
    """A new agent that imitates the path follower (`settings`) flying `env`'s
    drones for `steps` commands each (50 Hz: 550 is 11 s, about a lap and a
    half of the X500 on the first course; ended laps start again). Gaussian
    noise of `noise` is added to the commands sent, not to the ones learned;
    it is also the spread PPO starts exploring with. The agent's info keeps
    its `steps` (observations learned from) and `demonstrations` (laps the
    teacher finished). Use another environment for PPO.
    """
    if env.stop is not None:
        raise ValueError("the baseline cannot demonstrate a stop")
    if steps < 1 or epochs < 1 or not 0.0 < noise <= 1.0:
        raise ValueError("steps and epochs must be positive and noise in (0, 1]")
    teacher = BaselineAgent(env, settings)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    observations = []
    actions = []
    finishes = 0
    for _ in range(steps):
        target = teacher.act(obs)
        observations.append(obs)
        actions.append(target)
        obs, _, _, _, info = env.step(target + rng.normal(0.0, noise, target.shape))
        finishes += int(np.count_nonzero(info["status"] == FINISHED))
    if not finishes:
        raise ValueError(
            "no demonstration finished, check the course and baseline settings "
            "or collect more steps"
        )
    agent = fit_actions(
        np.vstack(observations),
        np.vstack(actions),
        np.random.default_rng(seed),
        epochs=epochs,
        log_std=float(np.log(noise)),
    )
    agent.info.update(steps=len(observations) * env.n, demonstrations=finishes)
    return agent
