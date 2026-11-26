#!/usr/bin/env python3
"""小规模固定转移探针：检查高置信错误与三种损失的 logit 纠错梯度。"""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import numpy as np
import torch

from measure_mechanisms import ROOT, collect_episodes, load_checkpoint, make_env

from return_decomp.targets import encode_scalar_target


ENV_ID = os.environ.get("PROBE_ENV_ID", "dm_control/humanoid-walk-v0")
SEED = int(os.environ.get("PROBE_SEED", "3"))
STEPS = (int(os.environ.get("PROBE_OLD_STEP", "150000")),
         int(os.environ.get("PROBE_NEW_STEP", "250000")))
METHODS = ("cat_huber", "cat_brier", "mean_ce")
SAFE_ENV = ENV_ID.replace("/", "_")
OUTPUT = ROOT / (f"outputs/mechanism_followup/confident_wrong_{SAFE_ENV}_seed{SEED}"
                 f"_{STEPS[0] // 1000}k_{STEPS[1] // 1000}k.json")
SOURCES = tuple(f"ref_{step // 1000}k" for step in STEPS)


def path_for(method: str, step: int) -> Path:
    if ENV_ID == "dm_control/humanoid-walk-v0":
        stage = "factorial-e1-brier-humanoid-walk-500k" if method == "cat_brier" else "factorial-e1-humanoid-walk-500k"
    elif ENV_ID == "dm_control/humanoid-run-v0":
        stage = "replication-dmc-humanoid-run-500k-5seed"
    elif ENV_ID == "h1hand-slide-v0":
        stage = "replication-h1-slide-500k-5seed"
    elif ENV_ID == "h1hand-run-v0":
        stage = "none-h1-run"  # 只有 2M runs，由下面的 H1 回退逻辑查找
    else:
        raise ValueError(f"本小诊断尚未配置任务 {ENV_ID}")
    pattern = f"{stage}__{SAFE_ENV}__{method}__seed{SEED}__*"
    runs = list((ROOT / "outputs/checkpoints").glob(pattern))
    if ENV_ID.startswith("h1hand") and not any((r / f"step_{step:09d}.pt").is_file() for r in runs):
        # 500k 之后的 H1 checkpoint 来自 2M runs：Cat-Huber 在 factorial-e1-h1，MeanCE 在 confirmatory-h1-3；
        # 若同一 seed 有中断与补跑两个目录，取含最终 checkpoint 的那个。
        alt = {"cat_huber": "factorial-e1-h1-cat-huber-2m", "mean_ce": "confirmatory-h1-3"}.get(method)
        cands = list((ROOT / "outputs/checkpoints").glob(f"{alt}__{SAFE_ENV}__{method}__seed{SEED}__*")) if alt else []
        cands = [r for r in cands if (r / f"step_{step:09d}.pt").is_file()]
        complete = [r for r in cands if (r / "step_002000001.pt").is_file()]
        runs = complete or cands
    if not runs and ENV_ID == "dm_control/humanoid-walk-v0" and method == "mean_ce":
        # Humanoid-Walk MeanCE seeds 0-2 是 E1 十 seed 组复用的最初 early50k 短 run，checkpoint 存在该阶段下。
        pattern = f"mechanism-gap2-early50k__{SAFE_ENV}__{method}__seed{SEED}__*"
        runs = list((ROOT / "outputs/checkpoints").glob(pattern))
    if len(runs) != 1:
        raise RuntimeError(f"预期唯一 checkpoint 目录，实际 {len(runs)}: {pattern}")
    result = runs[0] / f"step_{step:09d}.pt"
    if not result.is_file():
        raise FileNotFoundError(result)
    return result


ONLINE_TARGET_FALLBACK_USED: list[str] = []


def load_models(env, method: str, step: int, device: torch.device):
    path = path_for(method, step)
    blob = torch.load(path, map_location="cpu", weights_only=True)
    actor, c1, c2, cfg = load_checkpoint(env, path, torch.device("cpu"))
    target_actor, t1, t2 = copy.deepcopy(actor), copy.deepcopy(c1), copy.deepcopy(c2)
    online_key = {"target_actor": "actor", "target_critic1": "critic1", "target_critic2": "critic2"}
    for model, key in ((target_actor, "target_actor"), (t1, "target_critic1"), (t2, "target_critic2")):
        if key not in blob and os.environ.get("PROBE_ONLINE_TARGET_FALLBACK") == "1":
            # 早期 2M checkpoint 未保存目标网络：显式开关下用同一 checkpoint 的在线网络近似（Polyak τ=0.0025）。
            key = online_key[key]
            ONLINE_TARGET_FALLBACK_USED.append(str(path))
        model.load_state_dict(blob[key])
        model.to(device).eval()
    return actor, c1.to(device).eval(), target_actor, t1, t2, cfg


def nstep_arrays(episodes, gamma: float, nstep: int):
    states, actions, rewards, discounts, next_states, origins = [], [], [], [], [], []
    for source, episode in episodes:
        for t, row in enumerate(episode):
            end = min(t + nstep, len(episode))
            states.append(row[0])
            actions.append(row[1])
            rewards.append(sum(gamma ** j * episode[t + j][2] for j in range(end - t)))
            discounts.append(0.0 if episode[end - 1][4] else gamma ** (end - t))
            next_states.append(episode[end - 1][3])
            origins.append(source)
    return (np.asarray(states, np.float32), np.asarray(actions, np.float32),
            np.asarray(rewards, np.float32), np.asarray(discounts, np.float32),
            np.asarray(next_states, np.float32), np.asarray(origins))


def target_values(target_actor, t1, t2, rewards, discounts, next_states):
    with torch.no_grad():
        next_action = target_actor(next_states)
        bootstrap = torch.minimum(t1.q_value(next_states, next_action).flatten(),
                                  t2.q_value(next_states, next_action).flatten())
        return rewards + discounts * bootstrap


def mean(values: torch.Tensor) -> float | None:
    return float(values.float().mean().item()) if values.numel() else None


def median(values: torch.Tensor) -> float | None:
    return float(values.float().median().item()) if values.numel() else None


def diagnostic(critic, states, actions, y_old, y_new, origins):
    with torch.no_grad():
        logits = critic(states, actions)
        p = logits.softmax(1)
        z = critic.support
        q = (p * z).sum(1)
        m_old = encode_scalar_target(y_old, z)
        m_new = encode_scalar_target(y_new, z)
        mode_prob, mode = p.max(1)
        mode_target_mass = m_new.gather(1, mode[:, None]).flatten()
        bin_width = float((z[1] - z[0]).item())
        changed = (y_new - y_old).abs() >= bin_width
        confident_wrong = ((mode_prob >= 0.9) & (mode_target_mass <= 0.1)
                           & ((q - y_new).abs() >= bin_width))
        # 三项梯度都按单样本 loss 求导，不含 batch mean 因子。
        ce_grad = p - m_new
        brier_error = p - m_new
        brier_grad = 2 * p * (brier_error - (p * brier_error).sum(1, keepdim=True))
        huber_residual = (q - y_new).clamp(-0.3, 0.3)
        huber_grad = huber_residual[:, None] * p * (z[None, :] - q[:, None])
        ce_old = (p - m_old).norm(dim=1)
        brier_old_error = p - m_old
        brier_old = (2 * p * (brier_old_error - (p * brier_old_error).sum(1, keepdim=True))).norm(dim=1)
        huber_old = ((q - y_old).clamp(-0.3, 0.3)[:, None]
                     * p * (z[None, :] - q[:, None])).norm(dim=1)
        ce_norm = ce_grad.norm(dim=1)
        brier_norm = brier_grad.norm(dim=1)
        huber_norm = huber_grad.norm(dim=1)
        result = {}
        for source in (*SOURCES, "all"):
            keep = torch.ones_like(changed) if source == "all" else origins[source]
            conflict = keep & confident_wrong
            drift = keep & changed
            result[source] = {
                "n": int(keep.sum()),
                "target_shift_ge_one_bin_frac": mean(changed[keep]),
                "prediction_max_probability_median": median(mode_prob[keep]),
                "prediction_max_probability_ge_09_frac": mean((mode_prob[keep] >= 0.9)),
                "confident_wrong_n": int(conflict.sum()),
                "confident_wrong_after_one_bin_target_shift_n": int((conflict & drift).sum()),
                "confident_wrong_frac": mean(confident_wrong[keep]),
                "ce_logit_grad_norm_median_on_conflict": median(ce_norm[conflict]),
                "brier_logit_grad_norm_median_on_conflict": median(brier_norm[conflict]),
                "huber_logit_grad_norm_median_on_conflict": median(huber_norm[conflict]),
                "brier_over_ce_grad_median_on_conflict": median((brier_norm / ce_norm.clamp_min(1e-12))[conflict]),
                "brier_over_ce_grad_median_all": median((brier_norm / ce_norm.clamp_min(1e-12))[keep]),
                "old_target_ce_logit_grad_norm_median": median(ce_old[keep]),
                "old_target_brier_logit_grad_norm_median": median(brier_old[keep]),
                "old_target_huber_logit_grad_norm_median": median(huber_old[keep]),
                "q_minus_old_target_abs_median": median((q - y_old).abs()[keep]),
                "q_minus_new_target_abs_median": median((q - y_new).abs()[keep]),
            }
        return result


def main():
    torch.set_num_threads(1)
    # 可用 CUDA_VISIBLE_DEVICES=1 将物理 GPU1 映射为进程内 cuda:0。
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env = make_env(ENV_ID, 0, 0, False, "", evaluation=True)()
    try:
        # 只新采两条确定性 rollout；数据不属于旧训练 replay。
        collected = []
        reference = {}
        cfg = None
        for step in STEPS:
            actor, _, ta, t1, t2, cfg = load_models(env, "mean_ce", step, device)
            episodes = collect_episodes(env, actor, torch.device("cpu"), seed=910_000 + step,
                                        min_states=500, min_episodes=1)
            collected.extend((f"ref_{step // 1000}k", episode) for episode in episodes)
            reference[step] = (ta, t1, t2)
            print(f"参考策略 {step}: {len(episodes[0])} transitions, return={sum(row[2] for row in episodes[0]):.2f}", flush=True)
        states, actions, rewards, discounts, next_states, origins = nstep_arrays(
            collected, cfg["gamma"], cfg["n_step"])
        s = torch.as_tensor(states, device=device)
        a = torch.as_tensor(actions, device=device)
        r = torch.as_tensor(rewards, device=device)
        d = torch.as_tensor(discounts, device=device)
        ns = torch.as_tensor(next_states, device=device)
        with torch.no_grad():
            y_old = target_values(*reference[STEPS[0]], r, d, ns)
            y_new = target_values(*reference[STEPS[1]], r, d, ns)
        origin_tensor = np.asarray(origins)
        origin_mask = {name: torch.as_tensor(origin_tensor == name, device=device)
                       for name in SOURCES}
        # 下游只读 logits；统一用同一组 target，避免方法间 Bellman 标签不同。
        result = {"protocol": "exploratory fresh-rollout probe; not original replay or causal test",
                  "environment": ENV_ID, "seed": SEED, "checkpoint_step": STEPS[0],
                  "reference_target_steps": list(STEPS), "device": str(device),
                  "n_transitions": len(states), "gamma": cfg["gamma"], "n_step": cfg["n_step"],
                  "support": [cfg["v_min"], cfg["v_max"], cfg["num_atoms"]],
                  "target_shift_abs_median": median((y_new - y_old).abs()),
                  "methods": {}}
        for method in METHODS:
            _, critic, _, _, _, _ = load_models(env, method, STEPS[0], device)
            result["methods"][method] = diagnostic(critic, s, a, y_old, y_new, origin_mask)
            print(f"{method}: conflict={result['methods'][method]['all']['confident_wrong_n']}", flush=True)
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
        print(f"结果：{OUTPUT}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
