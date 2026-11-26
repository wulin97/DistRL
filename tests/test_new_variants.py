import sys
from pathlib import Path

import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.config import TrainConfig
from return_decomp.losses import huber_loss
from return_decomp.trainer import _critic


def test_cat_huber_uses_categorical_head_and_huber_on_expected_q():
    cfg = TrainConfig(critic_variant="cat_huber")
    obs = gym.spaces.Box(-1.0, 1.0, shape=(3,))
    act = gym.spaces.Box(-1.0, 1.0, shape=(2,))
    critic = _critic(cfg, obs, act)
    states = torch.randn(4, 3)
    actions = torch.randn(4, 2)
    q = critic.q_value(states, actions).flatten()
    loss = huber_loss(q, torch.ones_like(q), cfg.huber_beta)
    loss.backward()
    assert critic.head.out_features == cfg.num_atoms
    assert critic.head.weight.grad is not None
    assert torch.isfinite(critic.head.weight.grad).all()


def test_hl_gauss_uses_categorical_head():
    cfg = TrainConfig(critic_variant="hl_gauss")
    cfg.validate()
    assert cfg.categorical
