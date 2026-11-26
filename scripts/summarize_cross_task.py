#!/usr/bin/env python3
"""匹配的 H1-Slide / DMC Humanoid-Run 五方法早期 AUC 复现汇总。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray

from replication_reuse import reusable_run, validate_training_config


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("huber", "cat_huber", "cat_brier", "mean_ce", "p1_ce_aux")
THRESHOLDS = (100, 200, 300)
PHASES = {
    "rep_dmc": ("dm_control/humanoid-run-v0", "replication-dmc-humanoid-run-500k", 1000, 10, 50_000),
    "rep_h1": ("h1hand-slide-v0", "replication-h1-slide-500k", 700, 10, 50_000),
    "rep_dmc5": ("dm_control/humanoid-run-v0", "replication-dmc-humanoid-run-500k-5seed", 1000, 5, 100_000),
    "rep_h15": ("h1hand-slide-v0", "replication-h1-slide-500k-5seed", 700, 5, 100_000),
}
PRIMARY_COMPARISONS = (("mean_ce", "cat_huber"), ("mean_ce", "cat_brier"))
SECONDARY_COMPARISONS = (("p1_ce_aux", "huber"), ("p1_ce_aux", "mean_ce"),
                         ("cat_brier", "cat_huber"))
BOOTSTRAP_REPETITIONS = 10_000
BOOTSTRAP_SEED = 20261102


def eval_curve(run_dir: Path) -> dict[int, float]:
    event_files = list(run_dir.glob("events.out.tfevents.*"))
    if len(event_files) != 1:
        raise FileNotFoundError(f"Expected one event file in {run_dir}, got {event_files}")
    curve = {}
    for event in EventFileLoader(str(event_files[0])).Load():
        if event.step > 500_001:
            break
        if not event.HasField("summary"):
            continue
        for value in event.summary.value:
            if value.tag == "eval/mean_return":
                curve[event.step] = (float(make_ndarray(value.tensor)) if value.HasField("tensor")
                                     else float(value.simple_value))
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=PHASES)
    args = parser.parse_args()
    env_id, stage, divisor, seed_count, first_step = PHASES[args.phase]
    step_interval = 100_000 if first_step == 100_000 else 50_000
    steps = tuple(range(first_step, 500_001, step_interval))
    rows = []
    for method in METHODS:
        for seed in range(seed_count):
            run_dir = reusable_run(args.phase, env_id, method, seed)
            reused = run_dir is not None
            if not reused:
                pattern = f"{stage}__{env_id.replace('/', '_')}__{method}__seed{seed}__*"
                checkpoints = list((ROOT / "outputs/checkpoints").glob(pattern))
                completed = [d for d in checkpoints if (d / "step_000500001.pt").is_file()]
                if len(completed) != 1:
                    raise RuntimeError(f"Expected one complete checkpoint directory for {pattern}, got {completed}")
                run_dir = ROOT / "outputs/runs" / completed[0].name
            if not run_dir.is_dir():
                raise FileNotFoundError(f"Missing run logs for complete checkpoint: {run_dir}")
            config = json.loads((run_dir / "config.json").read_text())
            validate_training_config(config, env_id, method, seed)
            if not reused:
                expected_recording = {"total_timesteps": 500_001,
                                      "eval_frequency": 50_000, "save_frequency": 50_000,
                                      "auxiliary_loss_weight": 1.0}
                if any(config.get(key) != value for key, value in expected_recording.items()):
                    raise ValueError(f"Mismatched recording config in {run_dir}")
            curve = eval_curve(run_dir)
            missing = set(steps) - set(curve)
            if missing:
                raise RuntimeError(f"Missing eval points {run_dir}: {sorted(missing)}")
            scores = np.array([curve[step] for step in steps], dtype=float)
            rows.append({"method": method, "seed": seed, "run_dir": str(run_dir),
                         "source": "reused_legacy" if reused else "new",
                         "auc": float(np.trapezoid(scores, steps) / (500_000 - first_step)),
                         "return_500k": float(scores[-1]),
                         "first_gt_200_step": next((s for s in steps if curve[s] > 200), None),
                         **{f"success_gt_{t}": int(scores[-1] > t) for t in THRESHOLDS}})
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    summary = {"phase": args.phase, "env_id": env_id, "success_bar_divisor_for_cross_task_plot": divisor,
               "steps": [first_step, 500_000], "training_seeds_per_method": seed_count,
               "eval_episodes_per_checkpoint": 10,
               "reused_legacy_runs": sum(row["source"] == "reused_legacy" for row in rows),
               "bootstrap": {"method": "independent method seed resampling, 95% percentile",
                             "repetitions": BOOTSTRAP_REPETITIONS, "seed": BOOTSTRAP_SEED},
               "primary_comparisons": [f"{a}_minus_{b}" for a, b in PRIMARY_COMPARISONS],
               "methods": {}, "auc_differences": {}}
    auc_by_method = {}
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        aucs = np.array([row["auc"] for row in selected])
        auc_by_method[method] = aucs
        boot = aucs[rng.integers(0, seed_count, size=(BOOTSTRAP_REPETITIONS, seed_count))].mean(axis=1)
        summary["methods"][method] = {
            "auc_mean": float(mean(aucs)), "auc_sd_across_seeds": float(stdev(aucs)),
            "auc_mean_ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "return_500k_mean": mean(row["return_500k"] for row in selected),
            "return_500k_sd": stdev(row["return_500k"] for row in selected),
            "success_counts": {str(t): sum(row[f"success_gt_{t}"] for row in selected)
                               for t in THRESHOLDS},
        }
    for first, second in PRIMARY_COMPARISONS + SECONDARY_COMPARISONS:
        a, b = auc_by_method[first], auc_by_method[second]
        a_boot = a[rng.integers(0, seed_count, size=(BOOTSTRAP_REPETITIONS, seed_count))].mean(axis=1)
        b_boot = b[rng.integers(0, seed_count, size=(BOOTSTRAP_REPETITIONS, seed_count))].mean(axis=1)
        summary["auc_differences"][f"{first}_minus_{second}"] = {
            "estimate": float(mean(a) - mean(b)),
            "ci95": np.quantile(a_boot - b_boot, [0.025, 0.975]).tolist(),
        }
    out = ROOT / "outputs/cross_task_replication" / args.phase
    out.mkdir(parents=True, exist_ok=True)
    with (out / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
