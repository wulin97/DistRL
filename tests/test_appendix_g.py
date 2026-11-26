"""附录 G 新增功能：SGD critic、reward 联合缩放、head/trunk 拆分变体。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gymnasium as gym
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from return_decomp.config import SPLIT_VARIANTS, TrainConfig
from return_decomp.gradient_paths import split_losses
from return_decomp.targets import categorical_brier_loss, categorical_cross_entropy, encode_scalar_target
from return_decomp.trainer import _critic, train

OBS = gym.spaces.Box(-1.0, 1.0, shape=(5,))
ACT = gym.spaces.Box(-1.0, 1.0, shape=(3,))


def _batch():
    torch.manual_seed(20261114)
    return torch.randn(16, 5), torch.randn(16, 3), torch.linspace(-2.0, 25.0, 16)


def _trunk(critic):
    return [*critic.fc1.parameters(), *critic.fc2.parameters(), *critic.norm1.parameters(), *critic.norm2.parameters()]


def _has_grad(params):
    return any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in params)


@pytest.mark.parametrize("variant", sorted(SPLIT_VARIANTS))
def test_split_routes_each_loss_to_one_parameter_group(variant):
    cfg = TrainConfig(critic_variant=variant, v_max=40.0)
    cfg.validate()
    assert cfg.categorical
    states, actions, targets = _batch()
    head_name, trunk_name = SPLIT_VARIANTS[variant]
    for part in ("head", "trunk"):
        critic = _critic(cfg, OBS, ACT)
        bins = encode_scalar_target(targets, critic.support)
        head_loss, trunk_loss, _ = split_losses(critic, states, actions, bins, head_name, trunk_name)
        (head_loss if part == "head" else trunk_loss).backward()
        assert _has_grad(critic.head.parameters()) == (part == "head")
        assert _has_grad(_trunk(critic)) == (part == "trunk")


@pytest.mark.parametrize("variant", sorted(SPLIT_VARIANTS))
def test_split_uses_the_specified_losses(variant):
    cfg = TrainConfig(critic_variant=variant, v_max=40.0)
    critic = _critic(cfg, OBS, ACT)
    states, actions, targets = _batch()
    bins = encode_scalar_target(targets, critic.support)
    head_name, trunk_name = SPLIT_VARIANTS[variant]
    head_loss, trunk_loss, _ = split_losses(critic, states, actions, bins, head_name, trunk_name)
    logits = critic(states, actions)
    fn = {"ce": categorical_cross_entropy, "brier": categorical_brier_loss}
    assert torch.allclose(head_loss, fn[head_name](logits, bins))
    assert torch.allclose(trunk_loss, fn[trunk_name](logits, bins))


@pytest.mark.parametrize("scale", [0.1, 10.0])
def test_two_hot_labels_invariant_under_joint_scaling(scale):
    support = torch.linspace(-10.0, 40.0, 51)
    targets = torch.linspace(-12.0, 45.0, 97)
    assert torch.allclose(encode_scalar_target(targets * scale, support * scale),
                          encode_scalar_target(targets, support), atol=1e-4)  # float32 舍入


def test_config_validation_rejects_bad_options():
    with pytest.raises(ValueError):
        TrainConfig(reward_scale=0.0).validate()
    with pytest.raises(ValueError):
        TrainConfig(critic_optimizer="rmsprop").validate()


@pytest.mark.parametrize("kwargs", [
    {"critic_variant": "mean_ce", "critic_optimizer": "sgd", "critic_lr": 0.1},
    {"critic_variant": "split_brier_head_ce_trunk"},
    {"critic_variant": "split_ce_head_brier_trunk"},
    {"critic_variant": "cat_huber", "reward_scale": 10.0, "v_min": -100.0, "v_max": 400.0},
])
def test_short_training_smoke(tmp_path, kwargs):
    cfg = TrainConfig(env_id="Pendulum-v1", total_timesteps=400, learning_starts=200, num_envs=2,
                      batch_size=32, eval_frequency=200, eval_episodes=1, cuda=False,
                      output_dir=tmp_path, experiment_stage="test", **kwargs)
    run_dir = train(cfg)
    saved = json.loads((run_dir / "config.json").read_text())
    for key, value in kwargs.items():
        assert saved[key] == value


def test_p1_brier_aux_routes_like_ce_trunk_and_uses_brier():
    from return_decomp.gradient_paths import p1_losses
    cfg = TrainConfig(critic_variant="p1_brier_aux", v_max=40.0)
    cfg.validate()
    critic = _critic(cfg, OBS, ACT)
    assert critic.head.out_features == 1 and critic.aux_head.out_features == 51
    states, actions, targets = _batch()
    critic.q_value(states, actions).sum().backward()          # actor / target 只读标量头
    assert not _has_grad(critic.aux_head.parameters())
    critic.zero_grad()
    _, aux, _ = p1_losses(critic, states, actions, targets, 0.3, 1.0, "brier")
    aux.backward()                                             # 辅助 Brier 只到 trunk 与辅助头
    assert _has_grad(_trunk(critic)) and _has_grad(critic.aux_head.parameters())
    assert not _has_grad(critic.head.parameters())
    _, logits = critic.forward_both(states, actions)
    assert torch.allclose(aux, categorical_brier_loss(logits, encode_scalar_target(targets, critic.support)))


def test_p1_legacy_flags_unchanged():
    from return_decomp.gradient_paths import p1_losses
    critic = _critic(TrainConfig(critic_variant="p1_ce_aux", v_max=40.0), OBS, ACT)
    states, actions, targets = _batch()
    for flag, name in ((True, "ce"), (False, "huber")):
        a = p1_losses(critic, states, actions, targets, 0.3, 1.0, flag)[1]
        b = p1_losses(critic, states, actions, targets, 0.3, 1.0, name)[1]
        assert torch.equal(a, b)


def test_p1_brier_aux_short_training(tmp_path):
    cfg = TrainConfig(env_id="Pendulum-v1", total_timesteps=400, learning_starts=200, num_envs=2, batch_size=32,
                      eval_frequency=200, eval_episodes=1, cuda=False, output_dir=tmp_path,
                      experiment_stage="test", critic_variant="p1_brier_aux", v_max=40.0)
    run_dir = train(cfg)
    assert json.loads((run_dir / "config.json").read_text())["critic_variant"] == "p1_brier_aux"
