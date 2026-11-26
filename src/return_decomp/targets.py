from __future__ import annotations

from typing import Union

import torch
import torch.nn.functional as F


def select_twin_by_expectation(
    probabilities1: torch.Tensor,
    probabilities2: torch.Tensor,
    support: torch.Tensor,
):
    """Select one twin critic per sample using the lower expected Q value."""

    q1 = (probabilities1 * support).sum(dim=1)
    q2 = (probabilities2 * support).sum(dim=1)
    choose_first = (q1 <= q2).unsqueeze(1)
    selected_probabilities = torch.where(choose_first, probabilities1, probabilities2)
    selected_expectation = torch.minimum(q1, q2)
    return selected_probabilities, selected_expectation


def scalar_bellman_target(
    rewards: torch.Tensor,
    discounts: torch.Tensor,
    bootstrap_expectation: torch.Tensor,
) -> torch.Tensor:
    """Construct a scalar Bellman target with no distributional target input."""

    return rewards.flatten() + discounts.flatten() * bootstrap_expectation.flatten()


def encode_scalar_target(values: torch.Tensor, support: torch.Tensor) -> torch.Tensor:
    """Two-hot encode scalar Bellman targets on a fixed categorical support.

    This is the defining target for MeanCE: target information remains scalar;
    only the critic representation and optimization loss are categorical.
    """

    values = values.flatten().clamp(support[0], support[-1])
    delta = support[1] - support[0]
    positions = (values - support[0]) / delta
    lower = positions.floor().long().clamp(0, support.numel() - 1)
    upper = positions.ceil().long().clamp(0, support.numel() - 1)
    upper_weight = positions - lower.float()
    lower_weight = 1.0 - upper_weight

    target = torch.zeros(values.shape[0], support.numel(), device=values.device, dtype=values.dtype)
    target.scatter_add_(1, lower.unsqueeze(1), lower_weight.unsqueeze(1))
    target.scatter_add_(1, upper.unsqueeze(1), upper_weight.unsqueeze(1))
    return target


def encode_hl_gauss_target(values: torch.Tensor, support: torch.Tensor, sigma_bins: float) -> torch.Tensor:
    """Encode a scalar target as Gaussian bin masses, folding tails into edge atoms.

    This remains a scalar-information target. Its categorical expectation can
    differ slightly from the scalar input because of discretization and edges.
    """
    if sigma_bins <= 0:
        raise ValueError("sigma_bins must be positive")
    values = values.flatten().clamp(support[0], support[-1])
    delta = support[1] - support[0]
    sigma = delta * sigma_bins
    edges = (support[:-1] + support[1:]) / 2
    cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - values[:, None]) / (sigma * 2**0.5)))
    first = cdf[:, :1]
    middle = cdf[:, 1:] - cdf[:, :-1]
    last = 1.0 - cdf[:, -1:]
    return torch.cat((first, middle, last), dim=1)


def project_c51_target(
    next_probabilities: torch.Tensor,
    rewards: torch.Tensor,
    dones: torch.Tensor,
    discounts: Union[torch.Tensor, float],
    support: torch.Tensor,
) -> torch.Tensor:
    """Project a distributional Bellman target onto the fixed C51 support."""

    rewards = rewards.flatten()
    dones = dones.flatten()
    if isinstance(discounts, torch.Tensor):
        bootstrap = discounts.flatten()[:, None]
    else:
        bootstrap = (1.0 - dones[:, None]) * discounts
    transformed = rewards[:, None] + bootstrap * support[None, :]
    transformed = transformed.clamp(support[0], support[-1])
    delta = support[1] - support[0]
    positions = (transformed - support[0]) / delta
    lower = positions.floor().long().clamp(0, support.numel() - 1)
    upper = positions.ceil().long().clamp(0, support.numel() - 1)

    lower_weight = upper.float() - positions
    upper_weight = positions - lower.float()
    exact = lower == upper
    lower_weight = torch.where(exact, torch.ones_like(lower_weight), lower_weight)
    upper_weight = torch.where(exact, torch.zeros_like(upper_weight), upper_weight)

    target = torch.zeros_like(next_probabilities)
    target.scatter_add_(1, lower, next_probabilities * lower_weight)
    target.scatter_add_(1, upper, next_probabilities * upper_weight)
    return target


def categorical_cross_entropy(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return -(target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()


def categorical_brier_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean per-sample Brier score: sum_i (softmax(logits)_i - target_i)^2."""
    return (F.softmax(logits, dim=1) - target).square().sum(dim=1).mean()
