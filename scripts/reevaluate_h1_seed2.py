#!/usr/bin/env python3
"""对 H1-Run seed 2 的现有最终策略做配对初始种子的 30-episode 复评。"""
import csv
from pathlib import Path
from statistics import mean, stdev

import torch

from measure_mechanisms import checkpoint_path, collect_episodes, load_checkpoint, make_env, value_metrics


root = Path(__file__).resolve().parents[1]
env_id = "h1hand-run-v0"
device = torch.device("cpu")
torch.set_num_threads(1)
env = make_env(env_id, 0, 0, False, "", evaluation=True)()
rows = []
try:
    for method in ("mean_ce", "c51"):
        actor, c1, c2, cfg = load_checkpoint(env, checkpoint_path(env_id, method, 2, 2_000_000), device)
        episodes = collect_episodes(env, actor, device, seed=30_000, min_episodes=30)
        for index, ep in enumerate(episodes):
            metrics = value_metrics(actor, c1, c2, [ep], device, cfg["gamma"], cfg["n_step"])
            rows.append({"method": method, "seed": 2, "checkpoint": 2_000_000,
                         "reset_seed": 30_000 + index, "return": sum(t[2] for t in ep),
                         "length": len(ep), "terminated": int(ep[-1][4]), "truncated": int(ep[-1][5]),
                         "q_bias_mean": metrics["mc_q_bias_mean"],
                         "q_bias_abs_mean": metrics["mc_q_bias_abs_mean"],
                         "online_td_abs_mean": metrics["online_td_residual_abs_mean"],
                         "twin_abs_gap_mean": metrics["twin_abs_gap_mean"],
                         "mc_valid_states": metrics["mc_valid_states"]})
        selected = [r for r in rows if r["method"] == method]
        print(f"{method}: return={mean(r['return'] for r in selected):.1f}±{stdev(r['return'] for r in selected):.1f} "
              f"terminated={mean(r['terminated'] for r in selected):.3f} "
              f"q_bias={mean(r['q_bias_mean'] for r in selected):+.3f} "
              f"abs_bias={mean(r['q_bias_abs_mean'] for r in selected):.3f} "
              f"online_td={mean(r['online_td_abs_mean'] for r in selected):.3f}", flush=True)
finally:
    env.close()
output = root / "outputs/mechanism_pilot/h1_seed2_30episode_reeval.csv"
with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(output, flush=True)
