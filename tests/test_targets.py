import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.targets import encode_hl_gauss_target, encode_scalar_target, project_c51_target


def test_scalar_encoding_preserves_in_support_expectation():
    support = torch.linspace(-2.0, 2.0, 5)
    values = torch.tensor([-1.5, 0.0, 1.25])
    target = encode_scalar_target(values, support)
    assert torch.allclose(target.sum(dim=1), torch.ones(3))
    assert torch.allclose((target * support).sum(dim=1), values)


def test_scalar_encoding_clips_out_of_support_values():
    support = torch.linspace(-1.0, 1.0, 5)
    target = encode_scalar_target(torch.tensor([-5.0, 5.0]), support)
    assert torch.equal(target.argmax(dim=1), torch.tensor([0, 4]))
    assert torch.allclose(target.sum(dim=1), torch.ones(2))


def test_c51_projection_preserves_probability_mass():
    support = torch.linspace(-2.0, 2.0, 5)
    probabilities = torch.tensor([[0.05, 0.15, 0.50, 0.20, 0.10]])
    projected = project_c51_target(
        probabilities,
        rewards=torch.tensor([0.25]),
        dones=torch.tensor([0.0]),
        discounts=torch.tensor([0.9]),
        support=support,
    )
    assert torch.all(projected >= 0)
    assert torch.allclose(projected.sum(dim=1), torch.ones(1), atol=1e-6)


def test_terminal_c51_target_is_scalar_encoding():
    support = torch.linspace(-2.0, 2.0, 5)
    probabilities = torch.tensor([[0.10, 0.20, 0.40, 0.20, 0.10]])
    projected = project_c51_target(
        probabilities,
        rewards=torch.tensor([0.5]),
        dones=torch.tensor([1.0]),
        discounts=0.9,
        support=support,
    )
    expected = encode_scalar_target(torch.tensor([0.5]), support)
    assert torch.allclose(projected, expected)


def test_hl_gauss_encoding_is_soft_and_uses_only_scalar_values():
    support = torch.linspace(-2.0, 2.0, 5)
    values = torch.tensor([-0.5, 0.0, 0.5])
    target = encode_hl_gauss_target(values, support, 0.75)
    assert target.shape == (3, 5)
    assert torch.all(target >= 0)
    assert torch.allclose(target.sum(dim=1), torch.ones(3), atol=1e-6)
    assert torch.all(target[:, 1:4] > 0)
    assert torch.allclose(target[1], target[1].flip(0), atol=1e-6)
    assert torch.allclose((target[1] * support).sum(), torch.tensor(0.0), atol=1e-6)


def test_hl_gauss_edge_tails_are_folded_into_edge_atoms():
    support = torch.linspace(-2.0, 2.0, 5)
    target = encode_hl_gauss_target(torch.tensor([-100.0, 100.0]), support, 0.75)
    assert torch.allclose(target.sum(dim=1), torch.ones(2), atol=1e-6)
    assert target[0, 0] > 0.5
    assert target[1, -1] > 0.5
