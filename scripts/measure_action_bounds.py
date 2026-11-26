#!/usr/bin/env python3
"""用现有 checkpoint 的确定性策略重新 rollout，测各动作维度的贴边比例。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from measure_mechanisms import STAGES, checkpoint_path, collect_episodes, episode_states, load_checkpoint, make_env, policy_actions, tensor


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", required=True, choices=STAGES)
    parser.add_argument("--steps", nargs="+", type=int, default=[1_000_000, 2_000_000])
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device("cpu")
    env = make_env(args.env_id, 0, 0, False, "", evaluation=True)()
    rows = []
    try:
        low, high = env.action_space.low, env.action_space.high
        span = high - low
        for method in ("mse", "huber", "mean_ce", "c51"):
            for seed in (0, 1, 2):
                for step in args.steps:
                    actor, _, _, _ = load_checkpoint(env, checkpoint_path(args.env_id, method, seed, step), device)
                    episodes = collect_episodes(env, actor, device, seed=10_000 + seed * 100,
                                                min_states=512, min_episodes=3)
                    states = episode_states(episodes, 512)
                    actions = policy_actions(actor, tensor(states, device)).cpu().numpy()
                    margin = np.minimum(actions - low, high - actions) / span
                    row = {"env_id": args.env_id, "method": method, "seed": seed, "step": step,
                           "sampled_states": len(states), "action_dimensions": actions.shape[1],
                           "rollout_episodes": len(episodes),
                           "rollout_terminated_frac": sum(ep[-1][4] for ep in episodes) / len(episodes),
                           "rollout_truncated_frac": sum(ep[-1][5] for ep in episodes) / len(episodes),
                           "mean_episode_length": float(np.mean([len(ep) for ep in episodes]))}
                    for threshold, name in ((1e-4, "0p01pct"), (0.01, "1pct"), (0.05, "5pct")):
                        hit = margin <= threshold
                        row[f"bound_dim_frac_{name}"] = float(hit.mean())
                        row[f"bound_any_state_frac_{name}"] = float(hit.any(axis=1).mean())
                        row[f"bound_dims_per_state_{name}"] = float(hit.sum(axis=1).mean())
                        if name == "1pct":
                            row["per_dimension_bound_frac_1pct"] = json.dumps(hit.mean(axis=0).round(4).tolist())
                    rows.append(row)
                    print(f"done {args.env_id} {method} seed={seed} step={step}", flush=True)
    finally:
        env.close()
    output = ROOT / "outputs/mechanism_pilot" / f"{args.env_id.replace('/', '_')}_action_bounds.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output, flush=True)


if __name__ == "__main__":
    main()
