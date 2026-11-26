import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.replay import NStepReplayBuffer


def _buffer():
    return NStepReplayBuffer(
        size=16,
        observation_space=gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        device=torch.device("cpu"),
        n_envs=1,
        n_step=3,
        gamma=0.9,
    )


def test_truncation_flushes_without_crossing_episode_boundary():
    replay = _buffer()
    replay.add([[0.0]], [[1.0]], [[0.0]], [1.0], [False], [False])
    replay.add([[1.0]], [[2.0]], [[0.0]], [2.0], [False], [True])
    assert replay.current_size == 2
    assert np.allclose(replay.rewards[:2], [2.8, 2.0])
    assert np.allclose(replay.discounts[:2], [0.9**2, 0.9])
    assert len(replay.queues[0]) == 0


def test_true_termination_disables_bootstrap():
    replay = _buffer()
    replay.add([[0.0]], [[1.0]], [[0.0]], [1.0], [True], [False])
    assert replay.current_size == 1
    assert replay.discounts[0] == 0.0
