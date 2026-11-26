#!/usr/bin/env python3
"""按 run 等权汇总训练 episode 日志的短轨迹代理。"""
import csv
from pathlib import Path
from statistics import mean, stdev


path = Path("outputs/mechanism_pilot/episode_log_summary.csv")
rows = list(csv.DictReader(path.open(newline="")))
for env_id in ("dm_control/humanoid-walk-v0", "h1hand-run-v0"):
    print(f"\n{env_id}")
    for start in (0, 500_000, 1_000_000, 1_500_000):
        print(f"window {start}")
        for method in ("mse", "huber", "mean_ce", "c51"):
            group = [r for r in rows if r["env_id"] == env_id and r["method"] == method
                     and int(r["window_start"]) == start]
            if len(group) != 3:
                raise RuntimeError((env_id, method, start, len(group)))
            short = [float(r["short_episode_frac_lt_1000"]) for r in group]
            length = [float(r["mean_episode_length"]) for r in group]
            returns = [float(r["mean_training_episode_return"]) for r in group]
            print(f"  {method:7} short={mean(short):.3f}±{stdev(short):.3f} "
                  f"length={mean(length):.1f}±{stdev(length):.1f} "
                  f"return={mean(returns):.1f}±{stdev(returns):.1f}")
    if env_id == "h1hand-run-v0":
        print("C51 seed 2 per window:")
        for r in rows:
            if r["env_id"] == env_id and r["method"] == "c51" and int(r["seed"]) == 2:
                print(f"  {r['window_start']}–{r['window_end']}: short={float(r['short_episode_frac_lt_1000']):.3f} "
                      f"length={float(r['mean_episode_length']):.1f} "
                      f"episodes={r['episodes_logged']}")
