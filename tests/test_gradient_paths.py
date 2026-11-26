"""P1/P2 直接梯度路径与 Bellman target 口径测试。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.config import TrainConfig
from return_decomp.gradient_paths import p1_losses, p2_losses
from return_decomp.targets import encode_scalar_target
from return_decomp.trainer import _categorical_target, _critic


OBS = gym.spaces.Box(-1.0, 1.0, shape=(5,))
ACT = gym.spaces.Box(-1.0, 1.0, shape=(3,))


def _data():
    torch.manual_seed(20261029)
    states = torch.randn(8, 5)
    actions = torch.randn(8, 3)
    targets = torch.linspace(-1.0, 2.0, 8)
    return states, actions, targets


def _has_gradient(parameters):
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in parameters)


def _trunk(critic):
    return [*critic.fc1.parameters(), *critic.fc2.parameters(),
            *critic.norm1.parameters(), *critic.norm2.parameters()]


def test_p1_actor_and_target_read_only_scalar_head():
    for variant in ("p1_ce_aux", "p1_huber_aux"):
        critic = _critic(TrainConfig(critic_variant=variant), OBS, ACT)
        assert critic.head.out_features == 1
        assert critic.aux_head.out_features == 51
        states, actions, _ = _data()
        critic.q_value(states, actions).sum().backward()
        assert _has_gradient(_trunk(critic))
        assert _has_gradient(critic.head.parameters())
        assert not _has_gradient(critic.aux_head.parameters())


def test_p1_ce_and_control_auxiliary_gradients_reach_trunk():
    states, actions, targets = _data()
    for use_ce, variant in ((True, "p1_ce_aux"), (False, "p1_huber_aux")):
        critic = _critic(TrainConfig(critic_variant=variant), OBS, ACT)
        _, auxiliary_loss, _ = p1_losses(critic, states, actions, targets, 0.3, 1.0, use_ce)
        auxiliary_loss.backward()
        assert _has_gradient(_trunk(critic))
        assert _has_gradient(critic.aux_head.parameters())
        assert not _has_gradient(critic.head.parameters())


def test_p2_ce_updates_head_only_and_huber_updates_trunk_only():
    states, actions, targets = _data()
    critic = _critic(TrainConfig(critic_variant="p2_split"), OBS, ACT)
    target_distribution = encode_scalar_target(targets, critic.support)
    ce_loss, regression_loss, q = p2_losses(
        critic, states, actions, targets, target_distribution, 0.3)
    assert torch.allclose(q, critic.q_value(states, actions).flatten(), atol=1e-6)
    ce_loss.backward(retain_graph=True)
    assert _has_gradient(critic.head.parameters())
    assert not _has_gradient(_trunk(critic))
    critic.zero_grad(set_to_none=True)
    regression_loss.backward()
    assert _has_gradient(_trunk(critic))
    assert not _has_gradient(critic.head.parameters())


def test_p2_uses_mean_ce_scalar_target_and_two_hot_encoding():
    class DummyCritic:
        support = torch.linspace(-10.0, 40.0, 51)

        def probabilities(self, observations, actions):
            return torch.full((2, 51), 1 / 51)

    data = SimpleNamespace(next_observations=torch.zeros(2, 5),
                           rewards=torch.tensor([1.0, 2.0]),
                           discounts=torch.tensor([0.9, 0.0]))
    first, second = DummyCritic(), DummyCritic()
    action = torch.zeros(2, 3)
    p2_dist, p2_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="p2_split"), data, first, second, action)
    ce_dist, ce_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="mean_ce"), data, first, second, action)
    assert torch.equal(p2_scalar, ce_scalar)
    assert torch.equal(p2_dist, ce_dist)
