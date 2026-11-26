from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _init_linear(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
        nn.init.zeros_(module.bias)


class Actor(nn.Module):
    def __init__(self, observation_space, action_space, hidden_dim: int = 256):
        super().__init__()
        obs_dim = int(np.prod(observation_space.shape))
        action_dim = int(np.prod(action_space.shape))
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, action_dim)
        self.register_buffer(
            "action_scale",
            torch.as_tensor((action_space.high - action_space.low) / 2.0, dtype=torch.float32),
        )
        self.register_buffer(
            "action_bias",
            torch.as_tensor((action_space.high + action_space.low) / 2.0, dtype=torch.float32),
        )

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(observations.float()))
        x = F.relu(self.fc2(x))
        return torch.tanh(self.fc_mu(x)) * self.action_scale + self.action_bias


class CriticBackbone(nn.Module):
    def __init__(
        self,
        observation_space,
        action_space,
        output_dim: int,
        hidden_dim: int = 256,
        layer_norm: bool = True,
    ):
        super().__init__()
        input_dim = int(np.prod(observation_space.shape) + np.prod(action_space.shape))
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, output_dim)
        self.norm1 = nn.LayerNorm(hidden_dim) if layer_norm else nn.Identity()
        self.norm2 = nn.LayerNorm(hidden_dim) if layer_norm else nn.Identity()
        self.apply(_init_linear)

    def features(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        x = torch.cat((observations.float(), actions.float()), dim=1)
        x = F.silu(self.norm1(self.fc1(x)))
        x = F.silu(self.norm2(self.fc2(x)))
        return x

    def forward(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(observations, actions))


class ScalarCritic(CriticBackbone):
    def __init__(self, observation_space, action_space, hidden_dim: int = 256, layer_norm: bool = True):
        super().__init__(observation_space, action_space, 1, hidden_dim, layer_norm)

    def q_value(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return self(observations, actions)


class AuxiliaryScalarCritic(ScalarCritic):
    """标量 Q 给 actor/target；辅助 categorical 头只训练共享主干。"""

    def __init__(
        self, observation_space, action_space, num_atoms: int = 51,
        v_min: float = -10.0, v_max: float = 40.0,
        hidden_dim: int = 256, layer_norm: bool = True,
    ):
        super().__init__(observation_space, action_space, hidden_dim, layer_norm)
        self.aux_head = nn.Linear(hidden_dim, num_atoms)
        self.aux_head.apply(_init_linear)
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def forward_both(self, observations: torch.Tensor, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(observations, actions)
        return self.head(features), self.aux_head(features)


class CategoricalCritic(CriticBackbone):
    def __init__(
        self,
        observation_space,
        action_space,
        num_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 30.0,
        hidden_dim: int = 256,
        layer_norm: bool = True,
    ):
        super().__init__(observation_space, action_space, num_atoms, hidden_dim, layer_norm)
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def probabilities(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return F.softmax(self(observations, actions), dim=1)

    def q_value(self, observations: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        return (self.probabilities(observations, actions) * self.support).sum(dim=1, keepdim=True)
