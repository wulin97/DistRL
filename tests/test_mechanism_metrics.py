import pytest
import torch

from scripts.measure_mechanisms import ROOT, local_metrics, validate_final_pair


class QuadraticCritic(torch.nn.Module):
    def q_value(self, states, actions):
        return (2.0 * actions[:, :1].square() + actions[:, 1:2].square())


def test_quadratic_hessian_and_finite_difference():
    critic = QuadraticCritic()
    states = torch.zeros(16, 1)
    actions = torch.zeros(16, 2)
    bound = torch.tensor([[-1.0, -1.0]])
    first, _ = local_metrics(critic, states, actions, bound, -bound,
                             torch.Generator().manual_seed(7), n_dirs=16)
    second, _ = local_metrics(critic, states, actions, bound, -bound,
                              torch.Generator().manual_seed(7), n_dirs=16)
    assert first == second
    assert abs(first["hessian_max_eig_mean"] - 4.0) < 1e-5
    for eps in (0.01, 0.05, 0.1):
        assert 2.0 <= first[f"curvature_abs_{eps}"] <= 4.01
        assert 2.0 <= first[f"inward_curvature_abs_{eps}"] <= 4.01
        assert first[f"inward_curvature_valid_frac_{eps}"] == 1.0


def test_saved_final_pair_is_identical():
    pattern = "confirmatory-dmc3__dm_control_humanoid-walk-v0__mean_ce__seed0__*"
    if not list((ROOT / "outputs/checkpoints").glob(pattern)):
        pytest.skip("Optional integration check: download the original main-study checkpoints first")
    validate_final_pair("dm_control/humanoid-walk-v0", "mean_ce", 0)
