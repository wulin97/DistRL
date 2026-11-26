"""P1/P2 的 critic 梯度路径；actor 与 target 始终通过 critic.q_value 取值。"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses import huber_loss
from .targets import categorical_brier_loss, categorical_cross_entropy, encode_scalar_target

_CATEGORICAL_LOSSES = {"ce": categorical_cross_entropy, "brier": categorical_brier_loss}


def p1_losses(critic, observations, actions, scalar_target, beta: float,
              auxiliary_weight: float, use_ce):
    """两个头共享特征；辅助头梯度可到主干，但不直接进入 actor/target Q。

    use_ce：True / "ce" 为 CE 辅助头（CE-Trunk）；False / "huber" 为期望 Huber（CE-Trunk-Ctrl）；
    "brier" 为 Brier 辅助头（附录 G 补充的 Brier-Trunk 对照），三者结构与权重相同。
    """
    kind = {True: "ce", False: "huber"}.get(use_ce, use_ce)
    q, auxiliary_logits = critic.forward_both(observations, actions)
    main_loss = huber_loss(q.flatten(), scalar_target, beta)
    if kind in ("ce", "brier"):
        target_distribution = encode_scalar_target(scalar_target, critic.support)
        auxiliary_loss = _CATEGORICAL_LOSSES[kind](auxiliary_logits, target_distribution)
    elif kind == "huber":
        auxiliary_q = (auxiliary_logits.softmax(dim=1) * critic.support).sum(dim=1)
        auxiliary_loss = huber_loss(auxiliary_q, scalar_target, beta)
    else:
        raise ValueError(f"unknown auxiliary loss {use_ce!r}")
    return main_loss, auxiliary_weight * auxiliary_loss, q.flatten()


def p2_losses(critic, observations, actions, scalar_target, target_distribution, beta: float):
    """CE 仅更新头；期望 Q 的 Huber 回归仅更新主干。"""
    features = critic.features(observations, actions)
    ce_logits = F.linear(features.detach(), critic.head.weight, critic.head.bias)
    regression_logits = F.linear(features, critic.head.weight.detach(), critic.head.bias.detach())
    q_regression = (regression_logits.softmax(dim=1) * critic.support).sum(dim=1)
    ce_loss = categorical_cross_entropy(ce_logits, target_distribution)
    regression_loss = huber_loss(q_regression, scalar_target, beta)
    return ce_loss, regression_loss, q_regression


def split_losses(critic, observations, actions, target_distribution, head_loss: str, trunk_loss: str):
    """附录 G.1(b)：head 只接收 head_loss，trunk 只接收 trunk_loss；两者都针对同一 two-hot 目标。

    head 分支用 detach 的特征；trunk 分支用 detach 的 head 权重。actor 与 target 仍读取完整 critic。
    """
    features = critic.features(observations, actions)
    head_logits = F.linear(features.detach(), critic.head.weight, critic.head.bias)
    trunk_logits = F.linear(features, critic.head.weight.detach(), critic.head.bias.detach())
    head_value = _CATEGORICAL_LOSSES[head_loss](head_logits, target_distribution)
    trunk_value = _CATEGORICAL_LOSSES[trunk_loss](trunk_logits, target_distribution)
    q = (trunk_logits.detach().softmax(dim=1) * critic.support).sum(dim=1)
    return head_value, trunk_value, q
