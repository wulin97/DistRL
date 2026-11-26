#!/usr/bin/env python3
"""固定早期状态上测 50k–250k actor 动作梯度和动作区分度。"""
from __future__ import annotations

import csv
from pathlib import Path

import torch
import torch.nn.functional as F

from analyze_cat_huber_diagnostics import find_one, fixed_state_action_sets
from measure_mechanisms import ROOT, load_checkpoint, make_env


METHODS = ("huber", "cat_huber", "mean_ce")
STEPS = (50_000, 100_000, 150_000, 200_000, 250_000)
OUT = ROOT / "outputs/factorial_e1/actor_signal"
N_RANDOM = 8


def q_values(critic, states, actions):
    return critic.q_value(states, actions).flatten()


def action_gradients(critic, states, actions):
    action_var = actions.detach().clone().requires_grad_(True)
    q = q_values(critic, states, action_var)
    return torch.autograd.grad(q.sum(), action_var)[0].detach()


def gradient_summary(gradients):
    norms = gradients.norm(dim=1)
    return {"grad_norm_mean": float(norms.mean()),
            "grad_norm_median": float(norms.median()),
            "grad_norm_p90": float(torch.quantile(norms, 0.9)),
            "grad_norm_near_zero_frac": float((norms < 1e-6).float().mean())}


def gap_summary(gaps, prefix):
    return {f"{prefix}_mean": float(gaps.mean()),
            f"{prefix}_abs_mean": float(gaps.abs().mean()),
            f"{prefix}_median": float(gaps.median()),
            f"{prefix}_p10": float(torch.quantile(gaps, 0.1)),
            f"{prefix}_p90": float(torch.quantile(gaps, 0.9)),
            f"{prefix}_positive_frac": float((gaps > 0).float().mean())}


def random_action_q(critic, states, actions):
    n_states, n_random, n_actions = actions.shape
    expanded_states = states[:, None, :].expand(-1, n_random, -1).reshape(n_states * n_random, -1)
    with torch.no_grad():
        return q_values(critic, expanded_states, actions.reshape(n_states * n_random, n_actions)).reshape(
            n_states, n_random)


def cosine_summary(previous, current):
    prev_norm = previous.norm(dim=1)
    curr_norm = current.norm(dim=1)
    valid = (prev_norm >= 1e-6) & (curr_norm >= 1e-6)
    if not bool(valid.any()):
        return {"cosine_mean": float("nan"), "cosine_median": float("nan"), "valid_frac": 0.0}
    cosine = F.cosine_similarity(previous[valid], current[valid], dim=1)
    return {"cosine_mean": float(cosine.mean()), "cosine_median": float(cosine.median()),
            "valid_frac": float(valid.float().mean())}


def write_csv(path: Path, rows):
    fields = sorted(set().union(*(row.keys() for row in rows)))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    env = make_env("dm_control/humanoid-walk-v0", 0, 0, False, "", evaluation=True)()
    try:
        states, fixed_actions = fixed_state_action_sets(env)["early_ref_50k"]
        n_states, n_actions = len(states), fixed_actions.shape[1]
        low = torch.as_tensor(env.action_space.low, dtype=torch.float32)
        high = torch.as_tensor(env.action_space.high, dtype=torch.float32)
        scale = (high - low) / 2
        generator = torch.Generator().manual_seed(20261029)
        uniform = low + torch.rand((n_states, N_RANDOM, n_actions), generator=generator) * (high - low)
        noise = torch.randn((n_states, N_RANDOM, n_actions), generator=generator) * scale * 0.1
        rows, adjacent = [], []
        for method in METHODS:
            for seed in range(10):
                directory = find_one(ROOT / "outputs/checkpoints", method, seed)
                previous_gradients = {}
                for step in STEPS:
                    path = directory / f"step_{step:09d}.pt"
                    actor, critic1, _, cfg = load_checkpoint(env, path, torch.device("cpu"))
                    with torch.no_grad():
                        actor_actions = actor(states)
                        q_actor = q_values(critic1, states, actor_actions)
                        uniform_q = random_action_q(critic1, states, uniform)
                        local_actions = (actor_actions[:, None, :] + noise).clamp(low, high)
                        local_q = random_action_q(critic1, states, local_actions)
                        uniform_gap = q_actor - uniform_q.mean(dim=1)
                        local_gap = q_actor - local_q.mean(dim=1)
                    current = action_gradients(critic1, states, actor_actions)
                    fixed = action_gradients(critic1, states, fixed_actions)
                    base = {"method": method, "seed": seed, "step": step,
                            "checkpoint": str(path), "states": n_states,
                            "random_actions_per_state": N_RANDOM,
                            "q_actor_mean": float(q_actor.mean()),
                            "q_uniform_std_mean": float(uniform_q.std(dim=1, unbiased=False).mean()),
                            "q_local_std_mean": float(local_q.std(dim=1, unbiased=False).mean())}
                    rows.append({**base, **gradient_summary(current),
                                 **gap_summary(uniform_gap, "uniform_gap"),
                                 **gap_summary(local_gap, "local_gap")})
                    if previous_gradients:
                        for name, gradients in (("fixed_ref_actions", fixed),
                                                ("current_actor_actions", current)):
                            adjacent.append({"method": method, "seed": seed,
                                             "start_step": previous_gradients["step"], "end_step": step,
                                             "action_source": name,
                                             **cosine_summary(previous_gradients[name], gradients)})
                    previous_gradients = {"step": step, "fixed_ref_actions": fixed,
                                          "current_actor_actions": current}
                print(f"完成 {method} seed{seed}", flush=True)
    finally:
        env.close()
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "checkpoint_actor_signal.csv", rows)
    write_csv(OUT / "adjacent_gradient_cosine.csv", adjacent)
    print(f"写入 {len(rows)} 个 checkpoint 指标、{len(adjacent)} 个相邻梯度比较", flush=True)


if __name__ == "__main__":
    main()
