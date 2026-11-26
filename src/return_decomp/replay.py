from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, NamedTuple

import numpy as np
import torch


class Transition(NamedTuple):
    observation: np.ndarray
    next_observation: np.ndarray
    action: np.ndarray
    reward: float
    terminated: bool


@dataclass
class ReplaySample:
    observations: torch.Tensor
    next_observations: torch.Tensor
    actions: torch.Tensor
    rewards: torch.Tensor
    discounts: torch.Tensor


class NStepReplayBuffer:
    """Parallel n-step replay with an explicit per-sample bootstrap discount."""

    def __init__(self, size, observation_space, action_space, device, n_envs: int, n_step: int, gamma: float):
        self.capacity = int(size)
        self.device = device
        self.n_step = n_step
        self.gamma = gamma
        self.position = 0
        self.current_size = 0
        self.observations = np.empty((self.capacity, *observation_space.shape), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty((self.capacity, *action_space.shape), dtype=np.float32)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.discounts = np.empty(self.capacity, dtype=np.float32)
        self.queues: list[Deque[Transition]] = [deque() for _ in range(n_envs)]

    def add(self, observations, next_observations, actions, rewards, terminations, truncations) -> None:
        for index, queue in enumerate(self.queues):
            episode_end = bool(terminations[index] or truncations[index])
            queue.append(
                Transition(
                    observations[index],
                    next_observations[index],
                    actions[index],
                    float(rewards[index]),
                    bool(terminations[index]),
                )
            )
            if episode_end:
                while queue:
                    self._store(queue, min(self.n_step, len(queue)))
            elif len(queue) >= self.n_step:
                self._store(queue, self.n_step)

    def _store(self, queue: Deque[Transition], horizon: int) -> None:
        transitions = list(queue)[:horizon]
        first, last = transitions[0], transitions[-1]
        reward = sum((self.gamma**step) * transition.reward for step, transition in enumerate(transitions))
        discount = 0.0 if last.terminated else self.gamma**horizon
        index = self.position
        self.observations[index] = first.observation
        self.next_observations[index] = last.next_observation
        self.actions[index] = first.action
        self.rewards[index] = reward
        self.discounts[index] = discount
        self.position = (self.position + 1) % self.capacity
        self.current_size = min(self.current_size + 1, self.capacity)
        queue.popleft()

    def sample(self, batch_size: int) -> ReplaySample:
        indices = np.random.randint(0, self.current_size, size=batch_size)

        def tensor(values):
            return torch.as_tensor(values, device=self.device, dtype=torch.float32)

        return ReplaySample(
            observations=tensor(self.observations[indices]),
            next_observations=tensor(self.next_observations[indices]),
            actions=tensor(self.actions[indices]),
            rewards=tensor(self.rewards[indices]),
            discounts=tensor(self.discounts[indices]),
        )
