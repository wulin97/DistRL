#!/usr/bin/env python3
"""打印机制试测的描述性统计；不把三种子排序当成显著性检验。"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev


METRICS = (
    "grad_norm_mean", "neighbor_grad_cos", "neighbor_valid_frac", "curvature_abs_0.05",
    "curvature_valid_frac_0.05", "inward_neighbor_grad_cos", "inward_curvature_abs_0.05",
    "hessian_max_eig_mean", "layer2_stable_rank", "layer2_dormant_frac",
    "twin_abs_gap_mean", "q_drift_rel_mean", "checkpoint_grad_cos_mean",
    "mc_q_bias_mean", "mc_q_bias_abs_mean", "online_td_residual_abs_mean",
    "rollout_return_mean",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.files:
        with path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        print(f"\n{path}: {len(rows)} rows")
        if len(rows) != 144:
            print("WARNING: expected 4 methods × 3 seeds × 4 steps × 3 state sets = 144 rows")
        for state_set in ("common_fixed_action", "own_current_actor"):
            print(f"\n{state_set}, 2M (mean ± SD across 3 seeds)")
            for method in ("mse", "huber", "mean_ce", "c51"):
                selected = [r for r in rows if r["method"] == method and r["state_set"] == state_set
                            and int(r["step"]) == 2_000_000]
                if len(selected) != 3:
                    print(f"{method}: missing seed rows")
                    continue
                parts = []
                for metric in METRICS:
                    values = [float(r[metric]) for r in selected if r.get(metric) not in (None, "")
                              and math.isfinite(float(r[metric]))]
                    if len(values) == 3:
                        parts.append(f"{metric}={mean(values):.3f}±{stdev(values):.3f}")
                print(f"{method}: " + " | ".join(parts))
        print("\nH1 C51 seed-level time series (own states):")
        if "h1hand-run" in str(path):
            for seed in (0, 1, 2):
                chosen = sorted((r for r in rows if r["method"] == "c51" and r["state_set"] == "own_current_actor"
                                 and int(r["seed"]) == seed), key=lambda r: int(r["step"]))
                for r in chosen:
                    print(f"seed={seed} step={r['step']} return={r.get('rollout_return_mean', '')} "
                          f"bias={r.get('mc_q_bias_mean', '')} grad={r['grad_norm_mean']} "
                          f"twin={r['twin_abs_gap_mean']}")
        print("\nFirst saved checkpoint with own-rollout return >= 500 (threshold crossing; NOT return-matched):")
        for method in ("mse", "huber", "mean_ce", "c51"):
            for seed in (0, 1, 2):
                eligible = sorted((r for r in rows if r["method"] == method and r["state_set"] == "own_current_actor"
                                   and int(r["seed"]) == seed and r.get("rollout_return_mean")
                                   and float(r["rollout_return_mean"]) >= 500), key=lambda r: int(r["step"]))
                if eligible:
                    r = eligible[0]
                    print(f"{method} seed={seed}: step={r['step']} return={float(r['rollout_return_mean']):.1f} "
                          f"bias={float(r['mc_q_bias_mean']):.3f} rank2={float(r['layer2_stable_rank']):.3f}")
                else:
                    print(f"{method} seed={seed}: not reached at saved checkpoints")


if __name__ == "__main__":
    main()
