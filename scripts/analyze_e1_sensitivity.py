#!/usr/bin/env python3
"""E1：100/200/300 回报阈值敏感性与 50k–500k 归一化 AUC。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from summarize_e1_takeoff import METHODS, ROOT, eval_curve


STEPS = tuple(range(50_000, 500_001, 50_000))
THRESHOLDS = (100.0, 200.0, 300.0)
OUT = ROOT / "outputs/factorial_e1"


def main():
    rows = []
    for method in METHODS:
        for seed in range(10):
            _, curve = eval_curve(method, seed)
            missing = [step for step in STEPS if step not in curve]
            if missing:
                raise RuntimeError(f"{method} seed{seed} missing evaluations: {missing}")
            scores = np.array([curve[step] for step in STEPS])
            auc = float(np.trapezoid(scores, np.array(STEPS)) / (STEPS[-1] - STEPS[0]))
            row = {"method": method, "seed": seed, "return_500k": float(scores[-1]),
                   "auc_50k_500k": auc}
            for threshold in THRESHOLDS:
                key = f"success_gt_{int(threshold)}"
                row[key] = int(scores[-1] > threshold)
            rows.append(row)
    summary = {"auc_interval_steps": [STEPS[0], STEPS[-1]],
               "eval_episodes_per_checkpoint": 10,
               "thresholds": list(THRESHOLDS), "methods": {}}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        aucs = [row["auc_50k_500k"] for row in selected]
        summary["methods"][method] = {
            "success_counts": {str(int(threshold)): sum(row[f"success_gt_{int(threshold)}"]
                                                    for row in selected) for threshold in THRESHOLDS},
            "auc_mean": mean(aucs), "auc_sd_across_seeds": stdev(aucs),
            "return_500k_mean": mean(row["return_500k"] for row in selected),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "takeoff_sensitivity_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "takeoff_sensitivity_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
