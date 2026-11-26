#!/usr/bin/env python3
"""现有机制 CSV 的逐时间点、变化量、1M 配对分析；不做因果或显著性宣称。"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from scipy.stats import spearmanr


METRICS = ("mc_q_bias_abs_mean", "mc_q_bias_mean", "twin_abs_gap_mean", "online_td_residual_abs_mean")
STEPS = (500_000, 1_000_000, 1_500_000, 2_000_000)


def rho(pairs):
    if len(pairs) < 4:
        return float("nan")
    return float(spearmanr([x for x, _ in pairs], [y for _, y in pairs]).statistic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        rows = list(csv.DictReader(path.open(newline="")))
        own = {(r["method"], int(r["seed"]), int(r["step"])): r for r in rows
               if r["state_set"] == "own_current_actor"}
        print(f"\n{path}: {len(own)} run-time points")
        print("Spearman rho versus new-rollout return at each checkpoint (n=12; pooled methods):")
        for step in STEPS:
            line = []
            for metric in METRICS:
                pairs = [(float(r[metric]), float(r["rollout_return_mean"]))
                         for (method, seed, t), r in own.items() if t == step]
                line.append(f"{metric}={rho(pairs):+.3f}")
            print(step, " ".join(line))
        print("Spearman rho of adjacent changes in return versus metric (n=12 per interval):")
        for before, after in zip(STEPS, STEPS[1:]):
            line = []
            for metric in METRICS:
                pairs = []
                for method in ("mse", "huber", "mean_ce", "c51"):
                    for seed in (0, 1, 2):
                        r0, r1 = own[(method, seed, before)], own[(method, seed, after)]
                        pairs.append((float(r1[metric]) - float(r0[metric]),
                                      float(r1["rollout_return_mean"]) - float(r0["rollout_return_mean"])))
                line.append(f"{metric}={rho(pairs):+.3f}")
            print(f"{before}->{after}", " ".join(line))
        if "h1hand-run" in path.name:
            print("1M paired MeanCE/C51 by seed (own-policy states; different state distributions):")
            for seed in (0, 1, 2):
                for method in ("mean_ce", "c51"):
                    r = own[(method, seed, 1_000_000)]
                    print(f"seed={seed} {method} return={float(r['rollout_return_mean']):.1f} "
                          f"signed_bias={float(r['mc_q_bias_mean']):+.3f} "
                          f"abs_bias={float(r['mc_q_bias_abs_mean']):.3f} "
                          f"twin_gap={float(r['twin_abs_gap_mean']):.3f} "
                          f"online_td={float(r['online_td_residual_abs_mean']):.3f}")
            print("1M MeanCE/C51 common fixed (s,a) twin gap:")
            for method in ("mean_ce", "c51"):
                for seed in (0, 1, 2):
                    r = next(r for r in rows if r["state_set"] == "common_fixed_action"
                             and r["method"] == method and int(r["seed"]) == seed
                             and int(r["step"]) == 1_000_000)
                    print(f"{method} seed={seed} twin_gap={float(r['twin_abs_gap_mean']):.3f} "
                          f"q1_mean={float(r['q1_mean']):.3f}")


if __name__ == "__main__":
    main()
