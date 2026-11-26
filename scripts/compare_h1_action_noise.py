#!/usr/bin/env python3
"""复评 H1-Run seed 2：同一批 reset seeds 下，比较确定性与训练尺度探索噪声。"""
import csv
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch

from measure_mechanisms import checkpoint_path, load_checkpoint, make_env, tensor


ROOT = Path(__file__).resolve().parents[1]
device = torch.device("cpu")
torch.set_num_threads(1)
env = make_env("h1hand-run-v0", 0, 0, False, "", evaluation=True)()
rows = []
try:
    for method in ("mean_ce", "c51"):
        actor, _, _, cfg = load_checkpoint(env, checkpoint_path("h1hand-run-v0", method, 2, 2_000_000), device)
        for episode in range(30):
            rng = np.random.default_rng(50_000 + episode)
            obs, _ = env.reset(seed=30_000 + episode)
            total = 0.0
            length = 0
            while True:
                with torch.no_grad():
                    action = actor(tensor(obs, device)[None]).cpu().numpy()[0]
                action = np.clip(action + rng.normal(size=action.shape) *
                                 actor.action_scale.cpu().numpy() * cfg["exploration_noise"],
                                 env.action_space.low, env.action_space.high)
                obs, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                length += 1
                if terminated or truncated:
                    rows.append({"method": method, "seed": 2, "checkpoint": 2_000_000,
                                 "reset_seed": 30_000 + episode, "action_noise": cfg["exploration_noise"],
                                 "return": total, "length": length, "terminated": int(terminated),
                                 "truncated": int(truncated)})
                    break
        selected = [r for r in rows if r["method"] == method]
        print(f"{method} noisy: return={mean(r['return'] for r in selected):.1f}±{stdev(r['return'] for r in selected):.1f} "
              f"terminated={mean(r['terminated'] for r in selected):.3f}", flush=True)
finally:
    env.close()
output = ROOT / "outputs/mechanism_pilot/h1_seed2_30episode_action_noise.csv"
with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(output, flush=True)
