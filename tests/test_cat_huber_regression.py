"""固定标量监督下，验证 Cat-head + Huber 的前向和反向路径。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.config import TrainConfig
from return_decomp.losses import huber_loss
from return_decomp.trainer import _categorical_target, _critic


def test_expected_q_logit_gradient_identity():
    support = torch.linspace(-10.0, 40.0, 51)
    logits = torch.randn(4, 51, requires_grad=True)
    p = logits.softmax(dim=1)
    expected_q = (p * support).sum(dim=1)
    gradient = torch.autograd.grad(expected_q.sum(), logits)[0]
    expected_gradient = p * (support[None, :] - expected_q[:, None])
    assert torch.allclose(gradient, expected_gradient, atol=1e-6)


def test_cat_huber_and_mean_ce_use_identical_scalar_bellman_target():
    class DummyCritic:
        support = torch.tensor([-10.0, 0.0, 10.0])

        def __init__(self, probabilities):
            self._probabilities = probabilities

        def probabilities(self, observations, actions):
            return self._probabilities

    data = SimpleNamespace(next_observations=torch.zeros(2, 1), rewards=torch.tensor([1.0, 2.0]),
                           discounts=torch.tensor([0.9, 0.0]))
    action = torch.zeros(2, 1)
    first = DummyCritic(torch.tensor([[0.1, 0.2, 0.7], [0.2, 0.3, 0.5]]))
    second = DummyCritic(torch.tensor([[0.4, 0.5, 0.1], [0.3, 0.3, 0.4]]))
    cat_dist, cat_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="cat_huber"), data, first, second, action)
    mean_dist, mean_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="mean_ce"), data, first, second, action)
    assert cat_dist is None
    assert torch.equal(cat_scalar, mean_scalar)
    assert torch.allclose(mean_dist.sum(dim=1), torch.ones(2))


def test_cat_huber_fits_fixed_scalar_targets():
    torch.manual_seed(20261029)
    torch.set_num_threads(1)
    obs = gym.spaces.Box(-1.0, 1.0, shape=(6,))
    act = gym.spaces.Box(-1.0, 1.0, shape=(3,))
    states = torch.randn(64, 6)
    actions = torch.randn(64, 3)
    results = {}
    for target_value in (5.0, 20.0):
        cfg = TrainConfig(critic_variant="cat_huber", hidden_dim=256,
                          num_atoms=51, v_min=-10.0, v_max=40.0,
                          critic_lr=3e-4, huber_beta=0.3)
        critic = _critic(cfg, obs, act)
        optimizer = torch.optim.Adam(critic.parameters(), lr=cfg.critic_lr)
        target = torch.full((len(states),), target_value)
        with torch.no_grad():
            initial_mae = float((critic.q_value(states, actions).flatten() - target).abs().mean())
        for _ in range(1200):
            prediction = critic.q_value(states, actions).flatten()
            loss = huber_loss(prediction, target, cfg.huber_beta)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            final_mae = float((critic.q_value(states, actions).flatten() - target).abs().mean())
        assert final_mae < 0.05, (target_value, initial_mae, final_mae)
        assert final_mae < initial_mae / 100, (target_value, initial_mae, final_mae)
        results[target_value] = (initial_mae, final_mae)
    return results


if __name__ == "__main__":
    test_expected_q_logit_gradient_identity()
    test_cat_huber_and_mean_ce_use_identical_scalar_bellman_target()
    print(test_cat_huber_fits_fixed_scalar_targets())
