#!/usr/bin/env python3
"""读取 Humanoid-Walk 50k checkpoint，测 actor 饱和、动作梯度、表示与估值代理。"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import time

import numpy as np
import torch

from measure_mechanisms import (
    ROOT, checkpoint_path, collect_episodes, episode_states, feature_metrics,
    gradients, load_checkpoint, make_env, policy_actions, tensor, value_metrics,
)


ENV_ID = "dm_control/humanoid-walk-v0"
STAGE = "mechanism-gap2-early50k"
METHODS = ("mse", "huber", "mean_ce")
STEPS = tuple(range(50_000, 500_001, 50_000))
OUTPUT = ROOT / "outputs/mechanism_followup/early_gap2_metrics.csv"
QUEUE_STATE = ROOT / "outputs/launcher_logs/mechanism_gap2_early50k/state.json"


def new_checkpoint(method: str, seed: int, step: int) -> Path | None:
    pattern = f"{STAGE}__dm_control_humanoid-walk-v0__{method}__seed{seed}__*"
    runs = list((ROOT / "outputs/checkpoints").glob(pattern))
    if len(runs) != 1:
        return None
    path = runs[0] / f"step_{step:09d}.pt"
    # 保存直接写到目标文件，等待 mtime 稳定后再读取。
    if not path.is_file() or time.time() - path.stat().st_mtime < 10:
        return None
    return path


def actor_metrics(actor, critic, states: torch.Tensor) -> dict:
    with torch.no_grad():
        x = torch.relu(actor.fc1(states))
        x = torch.relu(actor.fc2(x))
        pre_tanh = actor.fc_mu(x)
        action = torch.tanh(pre_tanh) * actor.action_scale + actor.action_bias
        normalized = (action - actor.action_bias) / actor.action_scale
        pre_abs = pre_tanh.abs()
        saturation = normalized.abs() >= 0.98  # 对应动作区间每端 1% 的边界带。
        result = {
            "action_bound_dim_frac_1pct": float(saturation.float().mean()),
            "pre_tanh_abs_mean": float(pre_abs.mean()),
            "pre_tanh_abs_p90": float(torch.quantile(pre_abs.flatten(), 0.9)),
            "tanh_derivative_mean": float((1 - torch.tanh(pre_tanh).square()).mean()),
        }
    grad_norms = gradients(critic, states, action).norm(dim=1)
    result["action_grad_norm_mean"] = float(grad_norms.mean())
    result["action_grad_norm_std"] = float(grad_norms.std(unbiased=False))
    return result


def measure_one(env, common: torch.Tensor, method: str, seed: int, step: int, path: Path):
    device = torch.device("cpu")
    actor, critic1, critic2, cfg = load_checkpoint(env, path, device)
    episodes = collect_episodes(env, actor, device, seed=10_000 + seed * 100,
                                min_states=512, min_episodes=3)
    own = tensor(episode_states(episodes, 512), device)
    value = value_metrics(actor, critic1, critic2, episodes, device,
                          cfg["gamma"], cfg["n_step"])
    return_mean = float(np.mean([sum(r[2] for r in ep) for ep in episodes]))
    base = {"env_id": ENV_ID, "method": method, "seed": seed, "step": step,
            "checkpoint": str(path), "rollout_return_mean": return_mean,
            "rollout_episodes": len(episodes)}
    rows = []
    for state_set, states in (("own_current_actor", own), ("common_fixed_states", common)):
        actions = policy_actions(actor, states)
        row = {**base, "state_set": state_set, "sampled_states": len(states),
               **actor_metrics(actor, critic1, states),
               **feature_metrics(critic1, states, actions)}
        if state_set == "own_current_actor":
            row.update(value)
        rows.append(row)
    return rows


def write_rows(rows):
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = OUTPUT.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUTPUT)


def queue_finished():
    if not QUEUE_STATE.is_file():
        return False
    import json
    state = json.loads(QUEUE_STATE.read_text())
    return not state["pending"] and not state["running"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    existing = list(csv.DictReader(OUTPUT.open(newline=""))) if OUTPUT.is_file() else []
    done = {(row["method"], int(row["seed"]), int(row["step"])) for row in existing
            if row["state_set"] == "own_current_actor"}
    env = make_env(ENV_ID, 0, 0, False, "", evaluation=True)()
    try:
        reference, _, _, _ = load_checkpoint(
            env, checkpoint_path(ENV_ID, "mean_ce", 0, 2_000_000), torch.device("cpu"))
        reference_episodes = collect_episodes(env, reference, torch.device("cpu"),
                                             seed=987_000, min_states=512)
        common = tensor(episode_states(reference_episodes, 512), torch.device("cpu"))
        while True:
            progress = False
            for seed in (0, 1, 2):
                for method in METHODS:
                    for step in STEPS:
                        key = (method, seed, step)
                        if key in done:
                            continue
                        path = new_checkpoint(method, seed, step)
                        if path is None:
                            continue
                        try:
                            rows = measure_one(env, common, method, seed, step, path)
                        except (EOFError, RuntimeError) as exc:
                            # 写盘中的 checkpoint 允许下一轮重试；其他问题会在日志中保留。
                            print(f"暂缓 {key}: {exc}", flush=True)
                            continue
                        existing.extend(rows)
                        done.add(key)
                        write_rows(existing)
                        print(f"完成 {key}；累计 {len(done)}/90", flush=True)
                        progress = True
            if len(done) == len(METHODS) * 3 * len(STEPS):
                break
            if not args.watch:
                break
            if queue_finished() and not progress:
                missing = len(METHODS) * 3 * len(STEPS) - len(done)
                raise RuntimeError(f"训练队列已结束，但仍缺少 {missing} 个 checkpoint 指标")
            time.sleep(max(1, args.poll_seconds))
    finally:
        env.close()
    print(f"已测 {len(done)}/90；输出 {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
