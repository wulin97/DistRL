#!/usr/bin/env python3
"""Brier 队列完成后，与 E1 四变体按同一 50k 评估协议汇总。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import binomtest, fisher_exact

from summarize_e1_takeoff import ROOT, eval_curve


METHODS = ("mse", "huber", "cat_huber", "cat_brier", "mean_ce")
STEPS = tuple(range(50_000, 500_001, 50_000))
THRESHOLDS = (100.0, 200.0, 300.0)
OUT = ROOT / "outputs/factorial_e1_brier"
PRIMARY_THRESHOLD = 200
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 20261029


def main():
    rows = []
    for method in METHODS:
        for seed in range(10):
            run_dir, curve = eval_curve(method, seed)
            missing = set(STEPS) - set(curve)
            if missing:
                raise RuntimeError(f"{method} seed{seed} missing evaluations: {sorted(missing)}")
            scores = np.array([curve[step] for step in STEPS])
            first_200 = next((step for step in STEPS if curve[step] > 200.0), None)
            rows.append({"method": method, "seed": seed, "run_dir": str(run_dir),
                         "return_500k": float(scores[-1]),
                         "auc_50k_500k": float(np.trapezoid(scores, STEPS) / (STEPS[-1] - STEPS[0])),
                         "first_gt_200_step": first_200,
                         **{f"success_gt_{int(t)}": int(scores[-1] > t) for t in THRESHOLDS}})
    summary = {"auc_interval_steps": [STEPS[0], STEPS[-1]],
               "eval_episodes_per_checkpoint": 10, "thresholds": list(THRESHOLDS),
               "primary_threshold": PRIMARY_THRESHOLD,
               "bootstrap_repetitions": BOOTSTRAP_REPETITIONS,
               "bootstrap_seed": BOOTSTRAP_SEED,
               "fisher_test": "two-sided, alpha=0.05, independent 10-seed success counts",
               "methods": {}}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        aucs = np.array([row["auc_50k_500k"] for row in selected])
        bootstrap_means = aucs[rng.integers(0, len(aucs),
                                            size=(BOOTSTRAP_REPETITIONS, len(aucs)))].mean(axis=1)
        success_200 = sum(row[f"success_gt_{PRIMARY_THRESHOLD}"] for row in selected)
        success_ci = binomtest(success_200, len(selected)).proportion_ci(confidence_level=0.95,
                                                                          method="exact")
        summary["methods"][method] = {
            "n_complete": len(selected),
            "success_counts": {str(int(t)): sum(row[f"success_gt_{int(t)}"] for row in selected)
                               for t in THRESHOLDS},
            "success_200_rate_ci95_exact": [success_ci.low, success_ci.high],
            "return_500k_mean": mean(row["return_500k"] for row in selected),
            "auc_mean": float(mean(aucs)), "auc_sd_across_seeds": float(stdev(aucs)),
            "auc_mean_ci95_seed_bootstrap": np.quantile(bootstrap_means, [0.025, 0.975]).tolist(),
            "first_gt_200_steps": [row["first_gt_200_step"] for row in selected],
        }
    brier_success = summary["methods"]["cat_brier"]["success_counts"][str(PRIMARY_THRESHOLD)]
    ce_success = summary["methods"]["mean_ce"]["success_counts"][str(PRIMARY_THRESHOLD)]
    huber_success = summary["methods"]["cat_huber"]["success_counts"][str(PRIMARY_THRESHOLD)]
    p_vs_ce = float(fisher_exact([[brier_success, 10 - brier_success],
                                  [ce_success, 10 - ce_success]], alternative="two-sided").pvalue)
    p_vs_huber = float(fisher_exact([[brier_success, 10 - brier_success],
                                     [huber_success, 10 - huber_success]], alternative="two-sided").pvalue)
    if brier_success >= 7 and p_vs_ce >= 0.05:
        classification = "mean_ce_like_by_prespecified_rule"
    elif brier_success <= 2 and p_vs_huber >= 0.05:
        classification = "cat_huber_like_by_prespecified_rule"
    else:
        classification = "intermediate_or_inconclusive_by_prespecified_rule"
    summary["brier_decision"] = {
        "success_200": brier_success,
        "fisher_two_sided_p_vs_mean_ce": p_vs_ce,
        "fisher_two_sided_p_vs_cat_huber": p_vs_huber,
        "classification": classification,
        "caution": "Non-significant Fisher test is not evidence of equivalence; causal attribution remains limited by loss geometry and scale.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "takeoff_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "takeoff_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
