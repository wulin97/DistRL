#!/usr/bin/env python3
"""汇总已完成的 H1 最终配对复评；样本不足时只作描述性展示。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr

from evaluate_final_policy_pair import DEFAULT_OUT, H1_TASKS, METHODS


def write_csv(path: Path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    summaries = []
    for env_id in H1_TASKS:
        for method in METHODS:
            for seed in (0, 1, 2):
                path = DEFAULT_OUT / env_id / f"{method}__seed{seed}" / "summary.json"
                if path.is_file():
                    summaries.append(json.loads(path.read_text()))
    if not summaries:
        print("尚无完成的模型")
        return
    by_key = {(r["env_id"], r["method"], r["seed"]): r for r in summaries}
    model_rows = [{
        "env_id": r["env_id"], "method": r["method"], "seed": r["seed"],
        "deterministic_return_mean": r["deterministic_return_mean"],
        "noisy_return_mean": r["noisy_return_mean"],
        "noise_minus_deterministic_return": r["noise_minus_deterministic_return"],
        "deterministic_terminated_frac": r["deterministic_terminated_frac"],
        "noisy_terminated_frac": r["noisy_terminated_frac"],
        "q_peak_raw": r["q_peak_raw"],
        "q_peak_linear_adjusted": r["q_peak_linear_adjusted"],
        "action_bound_dim_fraction": r["action_bound_dim_fraction"],
    } for r in summaries]
    model_rows.sort(key=lambda r: (r["env_id"], r["method"], r["seed"]))
    write_csv(DEFAULT_OUT / "model_summary.csv", model_rows)
    paired = []
    for env_id in H1_TASKS:
        for seed in (0, 1, 2):
            a = by_key.get((env_id, "mean_ce", seed))
            b = by_key.get((env_id, "c51", seed))
            if a is None or b is None:
                continue
            paired.append({
                "env_id": env_id, "seed": seed,
                "deterministic_c51_minus_mean_ce": b["deterministic_return_mean"] - a["deterministic_return_mean"],
                "noisy_c51_minus_mean_ce": b["noisy_return_mean"] - a["noisy_return_mean"],
                "gap_change_noisy_minus_deterministic": (
                    b["noise_minus_deterministic_return"] - a["noise_minus_deterministic_return"]
                ),
                "q_peak_raw_c51_minus_mean_ce": b["q_peak_raw"] - a["q_peak_raw"],
                "q_peak_adjusted_c51_minus_mean_ce": (
                    b["q_peak_linear_adjusted"] - a["q_peak_linear_adjusted"]
                ),
            })
    write_csv(DEFAULT_OUT / "gap3_paired.csv", paired)
    print(f"完成模型 {len(summaries)}/72；MeanCE/C51 配对 {len(paired)}/18")
    for env_id in H1_TASKS:
        task = [r for r in paired if r["env_id"] == env_id]
        if task:
            print(f"{env_id} n={len(task)}: C51−MeanCE deterministic="
                  f"{mean(r['deterministic_c51_minus_mean_ce'] for r in task):+.1f}, "
                  f"noisy={mean(r['noisy_c51_minus_mean_ce'] for r in task):+.1f}, "
                  f"Δgap={mean(r['gap_change_noisy_minus_deterministic'] for r in task):+.1f}, "
                  f"ΔQpeak-adjusted={mean(r['q_peak_adjusted_c51_minus_mean_ce'] for r in task):+.3f}")
    if len(paired) == 18:
        # 去掉任务均值后，再做探索性的 seed 层面相关；不当作独立因果证据。
        centered = []
        for env_id in H1_TASKS:
            task = [r for r in paired if r["env_id"] == env_id]
            for row in task:
                centered.append((
                    row["q_peak_adjusted_c51_minus_mean_ce"]
                    - mean(r["q_peak_adjusted_c51_minus_mean_ce"] for r in task),
                    row["gap_change_noisy_minus_deterministic"]
                    - mean(r["gap_change_noisy_minus_deterministic"] for r in task),
                ))
        rho = spearmanr([x for x, _ in centered], [y for _, y in centered]).statistic
        print(f"任务中心化后的 18 对 seed：ΔQpeak-adjusted vs Δ噪声收益 Spearman rho={rho:+.3f}；仅探索性")


if __name__ == "__main__":
    main()
