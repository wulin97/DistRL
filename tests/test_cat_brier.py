"""Cat-Brier 的 target、概率损失与 logit 梯度检查。"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.config import TrainConfig
from return_decomp.targets import categorical_brier_loss, encode_scalar_target
from return_decomp.trainer import _categorical_target


def test_brier_uses_same_two_hot_target_as_mean_ce():
    class DummyCritic:
        support = torch.linspace(-10.0, 40.0, 51)

        def __init__(self, probabilities):
            self._probabilities = probabilities

        def probabilities(self, observations, actions):
            return self._probabilities

    data = SimpleNamespace(next_observations=torch.zeros(2, 1), rewards=torch.tensor([1.0, 2.0]),
                           discounts=torch.tensor([0.9, 0.0]))
    action = torch.zeros(2, 1)
    first = DummyCritic(torch.full((2, 51), 1 / 51))
    second = DummyCritic(torch.full((2, 51), 1 / 51))
    brier_target, brier_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="cat_brier"), data, first, second, action)
    ce_target, ce_scalar, _ = _categorical_target(
        TrainConfig(critic_variant="mean_ce"), data, first, second, action)
    assert torch.equal(brier_scalar, ce_scalar)
    assert torch.equal(brier_target, ce_target)
    assert torch.equal(brier_target, encode_scalar_target(brier_scalar, first.support))


def test_brier_gradient_matches_softmax_jacobian_formula():
    torch.manual_seed(20261029)
    logits = torch.randn(4, 7, requires_grad=True)
    target = encode_scalar_target(torch.tensor([-1.1, 0.0, 0.3, 1.4]), torch.linspace(-3, 3, 7))
    loss = categorical_brier_loss(logits, target)
    gradient = torch.autograd.grad(loss, logits)[0]
    probabilities = logits.softmax(dim=1)
    residual = probabilities - target
    expected = 2 * probabilities * (residual - (probabilities * residual).sum(dim=1, keepdim=True)) / len(logits)
    assert torch.allclose(gradient, expected, atol=1e-7)
    assert loss.item() >= 0
    assert categorical_brier_loss(torch.log(target.clamp_min(1e-7)), target).item() < 1e-8


def test_brier_can_fit_fixed_two_hot_targets():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        support = torch.linspace(-10.0, 40.0, 51)
        scalar_target = torch.tensor([5.4, 20.7])
        target = encode_scalar_target(scalar_target, support)
        logits = torch.nn.Parameter(torch.zeros(2, 51))
        optimizer = torch.optim.Adam([logits], lr=0.03)
        for _ in range(3000):
            optimizer.zero_grad()
            loss = categorical_brier_loss(logits, target)
            loss.backward()
            optimizer.step()
        fitted_q = (logits.softmax(dim=1) * support).sum(dim=1)
        assert loss.item() < 1e-4
        assert (fitted_q - scalar_target).abs().max().item() < 0.1
    finally:
        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    test_brier_uses_same_two_hot_target_as_mean_ce()
    test_brier_gradient_matches_softmax_jacobian_formula()
    test_brier_can_fit_fixed_two_hot_targets()
    print("Cat-Brier target, gradient and fixed-fit checks passed")
