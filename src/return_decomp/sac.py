"""第二 backbone：SAC，critic 可替换为与 TD3 实验相同的变体（2026-11-15）。

公平原则：除 SAC 固有部分（tanh-Gaussian 随机 actor、自动温度、soft Bellman 目标中的熵项、actor 用 min(Q1,Q2)）外，
其余与 TD3 矩阵一致：critic 结构（2×256 Linear–LayerNorm–SiLU）、n 步 replay（复用修正过的 NStepReplayBuffer，
逐样本折扣 Γ）、γ、batch、学习率、τ、预热、actor 与 target 每 policy_frequency 步更新一次、确定性评估、各 critic 损失。

Soft Bellman 目标（a' ~ π(·|s')，熵项与 bootstrap 一起乘 Γ = γ^h(1−d)）：
  标量：           y = r̄ + Γ [ min_i Q̄_i(s',a') − α log π(a'|s') ]
  MeanCE / Brier： m = two-hot(y)，其中 Q̄_i 为期望，取期望较低的 twin
  C51：            m = Σ_j p̄'_j · two-hot( r̄ + Γ [ v_j − α log π(a'|s') ] )（熵项进入每个 atom 的变换）
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter

from .config import TrainConfig
from .envs import make_env
from .losses import huber_loss, mse_loss
from .replay import NStepReplayBuffer
from .targets import (
    categorical_brier_loss,
    categorical_cross_entropy,
    encode_scalar_target,
    project_c51_target,
    scalar_bellman_target,
    select_twin_by_expectation,
)
from .trainer import _critic, _evaluate, _gradient_norm, _soft_update

SAC_VARIANTS = ("mse", "huber", "cat_huber", "cat_brier", "mean_ce", "c51")


@dataclass
class SACConfig(TrainConfig):
    """在 TrainConfig 上增加 SAC 专有设置；其余字段含义与 TD3 相同。"""

    alpha: float = 0.2                 # 初始温度（autotune 时为 exp(log_alpha) 的初值）
    autotune: bool = True
    alpha_lr: float = 3e-4
    target_entropy_scale: float = 1.0  # 目标熵 = −scale · |A|
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    experiment_stage: str = "sac-development"

    def validate(self) -> None:
        super().validate()
        if self.critic_variant not in SAC_VARIANTS:
            raise ValueError(f"SAC supports {SAC_VARIANTS}, got {self.critic_variant}")
        if self.alpha <= 0 or self.alpha_lr <= 0:
            raise ValueError("alpha and alpha_lr must be positive")


class GaussianActor(nn.Module):
    """tanh-squashed Gaussian；隐藏层与 TD3 actor 相同（2×256 ReLU）。forward 返回确定性动作（用于评估）。"""

    def __init__(self, observation_space, action_space, hidden_dim: int = 256,
                 log_std_min: float = -5.0, log_std_max: float = 2.0):
        super().__init__()
        obs_dim = int(np.prod(observation_space.shape))
        action_dim = int(np.prod(action_space.shape))
        self.fc1 = nn.Linear(obs_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_mean = nn.Linear(hidden_dim, action_dim)
        self.fc_log_std = nn.Linear(hidden_dim, action_dim)
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.register_buffer("action_scale",
                             torch.as_tensor((action_space.high - action_space.low) / 2.0, dtype=torch.float32))
        self.register_buffer("action_bias",
                             torch.as_tensor((action_space.high + action_space.low) / 2.0, dtype=torch.float32))

    def _stats(self, observations):
        x = F.relu(self.fc1(observations.float()))
        x = F.relu(self.fc2(x))
        log_std = torch.tanh(self.fc_log_std(x))
        log_std = self.log_std_min + 0.5 * (self.log_std_max - self.log_std_min) * (log_std + 1)
        return self.fc_mean(x), log_std

    def forward(self, observations):
        mean, _ = self._stats(observations)
        return torch.tanh(mean) * self.action_scale + self.action_bias

    def sample(self, observations):
        mean, log_std = self._stats(observations)
        std = log_std.exp()
        normal = torch.distributions.Normal(mean, std)
        x = normal.rsample()
        y = torch.tanh(x)
        action = y * self.action_scale + self.action_bias
        log_prob = normal.log_prob(x) - torch.log(self.action_scale * (1 - y.pow(2)) + 1e-6)
        return action, log_prob.sum(dim=1)


def sac_targets(config: SACConfig, data, target_critics, next_actions, next_log_pi, alpha: float):
    """返回 (target_distribution 或 None, 标量 soft 目标 y, 诊断字典)。"""
    entropy_bonus = -alpha * next_log_pi.flatten()
    diag = {"entropy_bonus_mean": entropy_bonus.mean()}
    if not config.categorical:
        next_q = torch.minimum(target_critics[0].q_value(data.next_observations, next_actions),
                               target_critics[1].q_value(data.next_observations, next_actions)).flatten()
        y = scalar_bellman_target(data.rewards, data.discounts, next_q + entropy_bonus)
        return None, y, diag
    support = target_critics[0].support
    p1 = target_critics[0].probabilities(data.next_observations, next_actions)
    p2 = target_critics[1].probabilities(data.next_observations, next_actions)
    selected, expectation = select_twin_by_expectation(p1, p2, support)
    y = scalar_bellman_target(data.rewards, data.discounts, expectation + entropy_bonus)
    if config.critic_variant == "cat_huber":
        return None, y, diag
    if config.critic_variant in ("cat_brier", "mean_ce"):
        return encode_scalar_target(y, support), y, diag
    # C51：熵项进入每个 atom，即 r̄ + Γ(v_j − α log π) = (r̄ − Γ α log π) + Γ v_j
    shifted_rewards = data.rewards.flatten() + data.discounts.flatten() * entropy_bonus
    atoms = shifted_rewards[:, None] + data.discounts.flatten()[:, None] * support[None, :]
    diag["c51_atoms_below"] = (selected * (atoms < support[0]).float()).sum(1).mean()   # 严格越界质量
    diag["c51_atoms_above"] = (selected * (atoms > support[-1]).float()).sum(1).mean()
    target = project_c51_target(selected, shifted_rewards, torch.zeros_like(shifted_rewards), data.discounts, support)
    return target, y, diag


def train_sac(config: SACConfig) -> Path:
    config.validate()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.backends.cudnn.deterministic = config.torch_deterministic
    device = torch.device("cuda" if config.cuda and torch.cuda.is_available() else "cpu")

    safe_env = config.env_id.replace("/", "_")
    run_name = f"{config.experiment_stage}__{safe_env}__sac_{config.critic_variant}__seed{config.seed}__{int(time.time())}"
    run_dir = config.output_dir / "runs" / run_name
    checkpoint_dir = config.output_dir / "checkpoints" / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    if config.save_model:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    serializable = asdict(config)
    serializable["output_dir"] = str(config.output_dir)
    serializable["algorithm"] = "sac"
    (run_dir / "config.json").write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    writer = SummaryWriter(str(run_dir))

    envs = gym.vector.SyncVectorEnv([make_env(config.env_id, config.seed + i, i, False, "") for i in range(config.num_envs)])
    evaluation_env = gym.vector.SyncVectorEnv([make_env(config.env_id, config.seed + 10_000, 0, False, "", evaluation=True)])
    obs_space, act_space = envs.single_observation_space, envs.single_action_space
    actor = GaussianActor(obs_space, act_space, config.hidden_dim, config.log_std_min, config.log_std_max).to(device)
    critics = [_critic(config, obs_space, act_space).to(device) for _ in range(2)]
    target_critics = [_critic(config, obs_space, act_space).to(device) for _ in range(2)]
    for c, t in zip(critics, target_critics):
        t.load_state_dict(c.state_dict())
    actor_optimizer = optim.Adam(actor.parameters(), lr=config.actor_lr)
    critic_parameters = list(critics[0].parameters()) + list(critics[1].parameters())
    critic_optimizer = optim.Adam(critic_parameters, lr=config.critic_lr)
    target_entropy = -config.target_entropy_scale * float(np.prod(act_space.shape))
    log_alpha = torch.tensor(math.log(config.alpha), device=device, requires_grad=True)
    alpha_optimizer = optim.Adam([log_alpha], lr=config.alpha_lr)
    alpha = config.alpha

    obs_space.dtype = np.float32
    replay = NStepReplayBuffer(config.buffer_size, obs_space, act_space, device, config.num_envs, config.n_step, config.gamma)
    observation, _ = envs.reset(seed=config.seed)
    observation = observation.astype(np.float32)
    started = time.time()
    actor_loss = torch.tensor(float("nan")); log_pi_mean = torch.tensor(float("nan"))

    def checkpoint(step):
        torch.save({"step": step, "config": serializable, "actor": actor.state_dict(),
                    "critic1": critics[0].state_dict(), "critic2": critics[1].state_dict(),
                    "target_critic1": target_critics[0].state_dict(), "target_critic2": target_critics[1].state_dict(),
                    "log_alpha": log_alpha.detach().cpu()}, checkpoint_dir / f"step_{step:09d}.pt")

    try:
        for step in range(config.total_timesteps):
            if step < config.learning_starts:
                actions = np.asarray([act_space.sample() for _ in range(config.num_envs)])
            else:
                with torch.no_grad():
                    actions = actor.sample(torch.as_tensor(observation, device=device))[0].cpu().numpy()
            next_observation, rewards, terminations, truncations, infos = envs.step(actions)
            next_observation = next_observation.astype(np.float32)
            real_next = next_observation.copy()
            for i, trunc in enumerate(truncations):
                if trunc and "final_observation" in infos:
                    real_next[i] = infos["final_observation"][i].astype(np.float32)
            replay.add(observation, real_next, actions, rewards * config.reward_scale, terminations, truncations)
            observation = next_observation
            if "final_info" in infos:
                for info in infos["final_info"]:
                    if info is not None:
                        writer.add_scalar("train/episodic_return", info["episode"]["r"], step)
            if step <= config.learning_starts:
                continue

            data = replay.sample(config.batch_size)
            with torch.no_grad():
                next_actions, next_log_pi = actor.sample(data.next_observations)
                target_distribution, y, diag = sac_targets(config, data, target_critics, next_actions, next_log_pi, alpha)
            v = config.critic_variant
            if v in ("cat_brier", "mean_ce", "c51"):
                loss_fn = categorical_brier_loss if v == "cat_brier" else categorical_cross_entropy
                critic_losses = [loss_fn(c(data.observations, data.actions), target_distribution) for c in critics]
                q_values = [c.q_value(data.observations, data.actions).flatten() for c in critics]
            else:
                q_values = [c.q_value(data.observations, data.actions).flatten() for c in critics]
                critic_losses = [mse_loss(q, y) if v == "mse" else huber_loss(q, y, config.huber_beta) for q in q_values]
            critic_loss = sum(critic_losses)
            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_grad_norm = _gradient_norm(critic_parameters)
            critic_optimizer.step()

            if step % config.policy_frequency == 0:
                new_actions, log_pi = actor.sample(data.observations)
                q_new = torch.minimum(critics[0].q_value(data.observations, new_actions),
                                      critics[1].q_value(data.observations, new_actions)).flatten()
                actor_loss = (alpha * log_pi - q_new).mean()
                actor_optimizer.zero_grad()
                actor_loss.backward()
                actor_optimizer.step()
                log_pi_mean = log_pi.detach().mean()
                if config.autotune:
                    alpha_loss = -(log_alpha * (log_pi.detach() + target_entropy)).mean()
                    alpha_optimizer.zero_grad()
                    alpha_loss.backward()
                    alpha_optimizer.step()
                    alpha = float(log_alpha.exp().item())
                for c, t in zip(critics, target_critics):
                    _soft_update(c, t, config.tau)

            if step % config.log_frequency == 0:
                writer.add_scalar("loss/critic", critic_loss.item() / 2.0, step)
                writer.add_scalar("loss/actor", actor_loss.item(), step)
                writer.add_scalar("sac/alpha", alpha, step)
                writer.add_scalar("sac/entropy", -log_pi_mean.item(), step)
                writer.add_scalar("sac/entropy_bonus_mean", diag["entropy_bonus_mean"].item(), step)
                writer.add_scalar("critic/q1_mean", q_values[0].mean().item(), step)
                writer.add_scalar("critic/q1_abs_target_error", (q_values[0] - y).abs().mean().item(), step)
                writer.add_scalar("critic/grad_norm", critic_grad_norm.item(), step)
                for name, qv in (("min", 0.0), ("p01", 0.01), ("p50", 0.5), ("p99", 0.99), ("max", 1.0)):
                    writer.add_scalar(f"target/soft_{name}", torch.quantile(y, qv).item(), step)
                if config.categorical:
                    sup = target_critics[0].support
                    writer.add_scalar("support/soft_target_below", (y < sup[0]).float().mean().item(), step)
                    writer.add_scalar("support/soft_target_above", (y > sup[-1]).float().mean().item(), step)
                    if "c51_atoms_below" in diag:
                        writer.add_scalar("support/c51_atoms_below_strict", diag["c51_atoms_below"].item(), step)
                        writer.add_scalar("support/c51_atoms_above_strict", diag["c51_atoms_above"].item(), step)
                writer.add_scalar("system/sps", int(step / max(time.time() - started, 1e-9)), step)

            if config.eval_frequency and step > 0 and step % config.eval_frequency == 0:
                mean_return, std_return = _evaluate(evaluation_env, actor, device, config.eval_episodes)
                writer.add_scalar("eval/mean_return", mean_return, step)
                writer.add_scalar("eval/std_return", std_return, step)
            if config.save_model and step > 0 and step % config.save_frequency == 0:
                checkpoint(step)
        if config.eval_frequency:
            mean_return, std_return = _evaluate(evaluation_env, actor, device, config.eval_episodes)
            writer.add_scalar("eval/mean_return", mean_return, config.total_timesteps)
            writer.add_scalar("eval/std_return", std_return, config.total_timesteps)
        if config.save_model:
            checkpoint(config.total_timesteps)
    finally:
        envs.close()
        evaluation_env.close()
        writer.close()
    return run_dir
