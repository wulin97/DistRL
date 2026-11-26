import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.targets import project_c51_target


def test_c51_projection_preserves_unclipped_bellman_expectation():
    support = torch.linspace(-2.0, 2.0, 5)
    probabilities = torch.tensor([[0.0, 0.2, 0.5, 0.3, 0.0]])
    reward = torch.tensor([0.1])
    discount = torch.tensor([0.5])

    projected = project_c51_target(
        probabilities,
        rewards=reward,
        dones=torch.zeros(1),
        discounts=discount,
        support=support,
    )

    expected = reward + discount * (probabilities * support).sum(dim=1)
    projected_expectation = (projected * support).sum(dim=1)
    assert torch.allclose(projected_expectation, expected, atol=1e-6)
