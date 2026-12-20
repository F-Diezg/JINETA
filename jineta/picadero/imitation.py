"""Start a policy by imitating a teacher (phase 15b; any teacher since phase
16, the automatic one in training: `picadero.teacher`).

Imitation (behaviour cloning): instead of finding by trial and error how to
fly, a new policy first copies a teacher. The teacher flies drones of the
target lab through the same interface as a policy (reading the onboard
estimate, giving thrust and body rates); its commands and the observations a
policy would get are collected, and the policy's network is fitted to give
the teacher's command for each observation (least squares, with Adam). PPO
then starts from a policy that already flies and only refines it. In phase
15b the teacher was the path follower of `picadero.baseline` slowed down to 3
m/s, chosen by hand for the X500 on the first course; since phase 16 it is
the automatic teacher, planned from the drone's and the course's files.

Two details make the copy fly on its own. The commands sent during collection
carry noise, so the drones leave the teacher's path a little and the teacher
shows how to come back to it (the fitted targets are the clean commands). And
the observation normaliser (the mean and spread each input is scaled by) is
fitted on the demonstrations and kept fixed while PPO refines the policy
(`PPOSettings.freeze_normalizer`): moved under a trained network, it changes
what the network sees.

A teacher that stops after the finish (the automatic one does) demonstrates
the stop too, when the environment asks for it (`CourseEnv(stop=...)`).
"""

from collections.abc import Callable

import numpy as np

from jineta.doma.network import Adam
from jineta.doma.policy import Agent
from jineta.escuadron.referee import FINISHED
from jineta.picadero.env import CourseEnv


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


def imitate(
    env: CourseEnv,
    act: Callable[[np.ndarray], np.ndarray],
    seed: int = 0,
    steps: int = 550,
    epochs: int = 25,
    noise: float = 0.06,
) -> Agent:
    """A new agent that imitates a teacher (`act`: the observations of `env`'s
    drones to their actions, as `Agent.act`) flying `env`'s drones for
    `steps` commands each (50 Hz; ended laps start again). Gaussian noise of
    `noise` is added to the commands sent, not to the ones learned; it is
    also the spread PPO starts exploring with. The agent's info keeps its
    `steps` (observations learned from) and `demonstrations` (laps the
    teacher finished). Use another environment for PPO.
    """
    if steps < 1 or epochs < 1 or not 0.0 < noise <= 1.0:
        raise ValueError("steps and epochs must be positive and noise in (0, 1]")
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    observations = []
    actions = []
    finishes = 0
    for _ in range(steps):
        target = act(obs)
        observations.append(obs)
        actions.append(target)
        obs, _, _, _, info = env.step(target + rng.normal(0.0, noise, target.shape))
        finishes += int(np.count_nonzero(info["status"] == FINISHED))
    if not finishes:
        raise ValueError(
            "no demonstration finished, check the course and the teacher or "
            "collect more steps"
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
