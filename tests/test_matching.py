import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.targets import (
    encode_scalar_target,
    scalar_bellman_target,
    select_twin_by_expectation,
)


def test_twin_selection_uses_lower_expected_q_per_sample():
    support = torch.tensor([0.0, 1.0, 2.0])
    probabilities1 = torch.tensor([[0.8, 0.2, 0.0], [0.0, 0.2, 0.8]])
    probabilities2 = torch.tensor([[0.0, 0.2, 0.8], [0.5, 0.5, 0.0]])

    selected, expectation = select_twin_by_expectation(probabilities1, probabilities2, support)

    assert torch.allclose(selected[0], probabilities1[0])
    assert torch.allclose(selected[1], probabilities2[1])
    assert torch.allclose(expectation, torch.tensor([0.2, 0.5]))


def test_mean_ce_target_contains_only_scalar_bellman_information():
    support = torch.tensor([0.0, 1.0, 2.0])
    rewards = torch.tensor([1.0, 2.0])
    discounts = torch.tensor([0.9, 0.0])
    bootstrap_expectation = torch.tensor([0.2, 0.5])

    scalar_target = scalar_bellman_target(rewards, discounts, bootstrap_expectation)
    encoded = encode_scalar_target(scalar_target, support)

    assert torch.allclose(scalar_target, torch.tensor([1.18, 2.0]))
    assert torch.allclose((encoded * support).sum(dim=1), scalar_target)
