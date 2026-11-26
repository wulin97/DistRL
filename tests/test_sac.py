"""SAC backbone：soft Bellman 目标（熵项与 Γ）、C51 熵项进入每个 atom、actor 与短训练。"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.sac import SACConfig, GaussianActor, sac_targets, train_sac
from return_decomp.targets import encode_scalar_target
from return_decomp.trainer import _critic

OBS = gym.spaces.Box(-1.0, 1.0, shape=(5,))
ACT = gym.spaces.Box(-1.0, 1.0, shape=(3,))


def _setup(variant):
    torch.manual_seed(1)
    cfg = SACConfig(critic_variant=variant, v_max=40.0)
    critics = [_critic(cfg, OBS, ACT) for _ in range(2)]
    data = SimpleNamespace(next_observations=torch.randn(8, 5), rewards=torch.rand(8),
                           discounts=torch.tensor([0.9269] * 6 + [0.0, 0.95]))
    next_actions = torch.rand(8, 3) * 2 - 1
    next_log_pi = torch.randn(8)
    return cfg, critics, data, next_actions, next_log_pi


def test_scalar_soft_target_discounts_entropy():
    cfg, critics, data, a, lp = _setup("huber")
    _, y, _ = sac_targets(cfg, data, critics, a, lp, alpha=0.3)
    q = torch.minimum(critics[0].q_value(data.next_observations, a), critics[1].q_value(data.next_observations, a)).flatten()
    expected = data.rewards + data.discounts * (q - 0.3 * lp)
    assert torch.allclose(y, expected, atol=1e-6)
    assert torch.allclose(y[6], data.rewards[6])          # 终止转移：没有熵项


def test_meance_target_is_two_hot_of_soft_target():
    cfg, critics, data, a, lp = _setup("mean_ce")
    m, y, _ = sac_targets(cfg, data, critics, a, lp, alpha=0.3)
    assert torch.allclose(m, encode_scalar_target(y, critics[0].support))


def test_c51_entropy_enters_every_atom():
    cfg, critics, data, a, lp = _setup("c51")
    support = critics[0].support
    # 把两个 target critic 的 head 改成恒定 one-hot 到第 j 个 atom（偏置主导），检验 m = two-hot(r + Γ(v_j − α log π))
    j = 20
    for c in critics:
        with torch.no_grad():
            c.head.weight.zero_(); c.head.bias.fill_(-1e4); c.head.bias[j] = 1e4
    m, y, _ = sac_targets(cfg, data, critics, a, lp, alpha=0.3)
    expected = encode_scalar_target(data.rewards + data.discounts * (support[j] - 0.3 * lp), support)
    assert torch.allclose(m, expected, atol=1e-5)
    assert torch.allclose((m * support).sum(1), y, atol=1e-4)   # 无裁剪时投影均值 = soft 标量目标


def test_gaussian_actor_bounds_and_log_prob():
    actor = GaussianActor(OBS, ACT)
    obs = torch.randn(64, 5)
    act, lp = actor.sample(obs)
    assert act.shape == (64, 3) and torch.isfinite(lp).all()
    assert (act.abs() <= 1.0 + 1e-6).all()
    mean, _ = actor._stats(obs)
    assert torch.allclose(actor(obs), torch.tanh(mean))


@pytest.mark.parametrize("variant", ["huber", "mean_ce", "c51", "cat_brier"])
def test_sac_short_training(tmp_path, variant):
    cfg = SACConfig(env_id="Pendulum-v1", total_timesteps=400, learning_starts=200, num_envs=2, batch_size=32,
                    eval_frequency=200, eval_episodes=1, cuda=False, output_dir=tmp_path,
                    experiment_stage="test", critic_variant=variant, v_max=40.0)
    run_dir = train_sac(cfg)
    saved = json.loads((run_dir / "config.json").read_text())
    assert saved["algorithm"] == "sac" and saved["critic_variant"] == variant
