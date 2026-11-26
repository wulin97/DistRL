#!/usr/bin/env python3
"""P1/P2 队列完成后按 E1 相同终点统计；训练 seed 是统计单位。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy.stats import binomtest, fisher_exact
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray

from summarize_e1_takeoff import ROOT, eval_curve as old_eval_curve


STAGE = "factorial-gradient-paths-500k"
NEW_METHODS = ("p1_ce_aux", "p1_huber_aux", "p2_split")
BASELINES = ("huber", "cat_huber", "mean_ce")
METHODS = BASELINES + NEW_METHODS
STEPS = tuple(range(50_000, 500_001, 50_000))
THRESHOLDS = (100, 200, 300)
OUT = ROOT / "outputs/gradient_paths"


def new_eval_curve(method: str, seed: int):
    prefix = f"{STAGE}__dm_control_humanoid-walk-v0__{method}__seed{seed}__*"
    complete_checkpoints = [d for d in (ROOT / "outputs/checkpoints").glob(prefix)
                            if (d / "step_000500001.pt").is_file()]
    if len(complete_checkpoints) != 1:
        raise FileNotFoundError(f"Expected exactly one complete checkpoint for {prefix}, found {complete_checkpoints}")
    run_dir = ROOT / "outputs/runs" / complete_checkpoints[0].name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Missing run logs for {run_dir}")
    config = json.loads((run_dir / "config.json").read_text())
    expected = {"critic_variant": method, "seed": seed, "total_timesteps": 500_001,
                "num_envs": 8, "gamma": 0.975, "policy_noise": 0.0,
                "v_min": -10.0, "v_max": 40.0, "num_atoms": 51,
                "eval_frequency": 50_000, "eval_episodes": 10,
                "auxiliary_loss_weight": 1.0}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Mismatched gradient-path protocol: {run_dir}")
    events = list(run_dir.glob("events.out.tfevents.*"))
    if len(events) != 1:
        raise FileNotFoundError(f"Expected one TensorBoard event file: {run_dir}")
    curve = {}
    for event in EventFileLoader(str(events[0])).Load():
        if event.HasField("summary"):
            for value in event.summary.value:
                if value.tag == "eval/mean_return":
                    curve[event.step] = (float(make_ndarray(value.tensor)) if value.HasField("tensor")
                                         else float(value.simple_value))
    return run_dir, curve


def main():
    rows = []
    for method in METHODS:
        for seed in range(10):
            run_dir, curve = (new_eval_curve(method, seed) if method in NEW_METHODS
                              else old_eval_curve(method, seed))
            missing = set(STEPS) - set(curve)
            if missing:
                raise RuntimeError(f"{method} seed{seed} missing evaluations: {sorted(missing)}")
            scores = np.array([curve[step] for step in STEPS])
            rows.append({"method": method, "seed": seed, "run_dir": str(run_dir),
                         "return_500k": float(scores[-1]),
                         "auc_50k_500k": float(np.trapezoid(scores, STEPS) / (STEPS[-1] - STEPS[0])),
                         "first_gt_200_step": next((s for s in STEPS if curve[s] > 200), None),
                         **{f"success_gt_{t}": int(scores[-1] > t) for t in THRESHOLDS}})
    rng = np.random.default_rng(20261102)
    summary = {"primary_threshold": 200, "thresholds": THRESHOLDS,
               "eval_episodes_per_checkpoint": 10, "training_seeds_per_method": 10,
               "auc_interval_steps": [50_000, 500_000],
               "bootstrap_repetitions": 10_000, "bootstrap_seed": 20261102,
               "primary_auc_differences": ["p1_ce_aux_minus_p1_huber_aux", "mean_ce_minus_p2_split"],
               "methods": {}, "auc_differences": {}, "comparisons": {}}
    auc_by_method = {}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        aucs = np.array([r["auc_50k_500k"] for r in selected])
        auc_by_method[method] = aucs
        bootstrap_means = aucs[rng.integers(0, 10, size=(10_000, 10))].mean(axis=1)
        counts = {str(t): sum(r[f"success_gt_{t}"] for r in selected) for t in THRESHOLDS}
        interval = binomtest(counts["200"], 10).proportion_ci(0.95, method="exact")
        summary["methods"][method] = {
            "success_counts": counts, "success_200_rate_ci95_exact": [interval.low, interval.high],
            "return_500k_mean": mean(r["return_500k"] for r in selected),
            "auc_mean": float(mean(aucs)), "auc_sd_across_seeds": float(stdev(aucs)),
            "auc_mean_ci95_seed_bootstrap": np.quantile(bootstrap_means, [0.025, 0.975]).tolist(),
            "first_gt_200_steps": [r["first_gt_200_step"] for r in selected],
        }
    auc_comparisons = (
        ("p1_ce_aux", "p1_huber_aux"), ("mean_ce", "p2_split"),
        ("p1_ce_aux", "huber"), ("p1_ce_aux", "mean_ce"),
        ("p1_huber_aux", "huber"), ("p2_split", "cat_huber"),
    )
    for first, second in auc_comparisons:
        a, b = auc_by_method[first], auc_by_method[second]
        a_boot = a[rng.integers(0, 10, size=(10_000, 10))].mean(axis=1)
        b_boot = b[rng.integers(0, 10, size=(10_000, 10))].mean(axis=1)
        summary["auc_differences"][f"{first}_minus_{second}"] = {
            "estimate": float(mean(a) - mean(b)),
            "ci95_independent_seed_bootstrap": np.quantile(a_boot - b_boot, [0.025, 0.975]).tolist(),
        }
    for first, second in (("p1_ce_aux", "p1_huber_aux"), ("p1_ce_aux", "mean_ce"),
                          ("p2_split", "mean_ce"), ("p2_split", "cat_huber")):
        a = summary["methods"][first]["success_counts"]["200"]
        b = summary["methods"][second]["success_counts"]["200"]
        summary["comparisons"][f"{first}_vs_{second}"] = {
            "counts": [a, b],
            "fisher_two_sided_p": float(fisher_exact([[a, 10 - a], [b, 10 - b]]).pvalue),
        }
    summary["caution"] = "P1/P2 isolate direct gradient routes, not online policy-data feedback or a unique feature mechanism."
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "takeoff_runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "takeoff_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
