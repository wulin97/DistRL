import torch
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_final_policy_pair import q_neighborhood


class FixedActor(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Identity()
        self.fc2 = torch.nn.Identity()
        self.fc_mu = torch.nn.Linear(2, 2)
        torch.nn.init.zeros_(self.fc_mu.weight)
        torch.nn.init.constant_(self.fc_mu.bias, 2.5)
        self.register_buffer("action_scale", torch.ones(2))
        self.register_buffer("action_bias", torch.zeros(2))


class LinearCritic(torch.nn.Module):
    def q_value(self, states, actions):
        return actions[:, :1] + 2 * actions[:, 1:2]


class ConcaveCritic(torch.nn.Module):
    def q_value(self, states, actions):
        return -actions.square().sum(dim=1, keepdim=True)


def test_linear_adjustment_removes_boundary_slope():
    actor = FixedActor()
    states = torch.zeros(64, 2).numpy()
    linear = q_neighborhood(actor, LinearCritic(), states, 0.1, 128, 64, 123)
    assert abs(linear["q_peak_raw"]) > 1e-3
    assert abs(linear["q_peak_linear_adjusted"]) < 1e-6
    concave = q_neighborhood(actor, ConcaveCritic(), states, 0.1, 128, 64, 123)
    assert concave["q_peak_linear_adjusted"] > 1e-4
