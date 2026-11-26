#!/usr/bin/env python3
"""按 run 为独立单位汇总 E0/H1 的 30-reset 最终评估。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate_dmc_final import METHODS, ROOT, TASKS as DMC_TASKS
from evaluate_final_policy_pair import H1_TASKS


def load_scores():
    tasks = (*DMC_TASKS, *H1_TASKS)
    scores = {method: np.empty((3, len(tasks)), dtype=np.float64) for method in METHODS}
    for task_index, task in enumerate(tasks):
        for method in METHODS:
            for seed in range(3):
                if task in DMC_TASKS:
                    path = (ROOT / "outputs/robust_final_eval/dmc" / task.replace("/", "_") /
                            f"{method}__seed{seed}" / "summary.json")
                else:
                    path = (ROOT / "outputs/mechanism_followup/final_policy_pair" / task /
                            f"{method}__seed{seed}" / "summary.json")
                if not path.is_file():
                    raise FileNotFoundError(f"Missing completed 30-reset result: {path}")
                row = json.loads(path.read_text())
                if row["episodes"] != 30:
                    raise ValueError(f"Expected 30 episodes in {path}")
                scores[method][seed, task_index] = row["deterministic_return_mean"]
    return tasks, scores


def iqm(x):
    flattened = np.sort(np.asarray(x).ravel())
    trim = int(np.floor(0.25 * len(flattened)))
    return float(flattened[trim:len(flattened)-trim].mean())


def poi(x, y):
    differences = x[:, None, :] - y[None, :, :]
    return float(((differences > 0) + 0.5 * (differences == 0)).mean())


def bootstrap_iqm(scores, repeats, rng):
    values = np.empty(repeats)
    for index in range(repeats):
        run_indices = rng.integers(0, scores.shape[0], size=scores.shape)
        sample = np.take_along_axis(scores, run_indices, axis=0)
        values[index] = iqm(sample)
    return np.quantile(values, [0.025, 0.975]).tolist()


def bootstrap_poi(x, y, repeats, rng):
    values = np.empty(repeats)
    for index in range(repeats):
        x_indices = rng.integers(0, x.shape[0], size=x.shape)
        y_indices = rng.integers(0, y.shape[0], size=y.shape)
        xs = np.take_along_axis(x, x_indices, axis=0)
        ys = np.take_along_axis(y, y_indices, axis=0)
        values[index] = poi(xs, ys)
    return np.quantile(values, [0.025, 0.975]).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20261028)
    args = parser.parse_args()
    tasks, raw_scores = load_scores()
    rng = np.random.default_rng(args.seed)
    # DMC 和 H1 的 episode return 均标度为 0–1000；以 1000 归一化，
    # 使 IQM 的数值可读。每个 run 是 30 reset 的均值，绝不把 episode 当独立 seed。
    scores = {method: values / 1000 for method, values in raw_scores.items()}
    subsets = {"all12": list(range(12)), "dmc6": list(range(6)), "h1_6": list(range(6, 12))}
    result = {"protocol": {"reset_seeds": list(range(30_000, 30_030)),
                           "run_unit": "30-episode mean per training seed",
                           "bootstrap": "stratified runs within fixed tasks, independent methods, percentile 95%",
                           "bootstrap_repetitions": args.bootstrap, "bootstrap_seed": args.seed,
                           "score_divisor": 1000}, "tasks": list(tasks), "per_task": {}, "aggregate": {}}
    for task_index, task in enumerate(tasks):
        result["per_task"][task] = {
            method: {"mean": float(raw_scores[method][:, task_index].mean()),
                     "sd_across_seeds": float(raw_scores[method][:, task_index].std(ddof=1)),
                     "seed_means": raw_scores[method][:, task_index].tolist()}
            for method in METHODS
        }
    for subset_name, indices in subsets.items():
        arrays = {method: values[:, indices] for method, values in scores.items()}
        aggregate = {"iqm": {}, "probability_of_improvement": {}}
        for method, values in arrays.items():
            aggregate["iqm"][method] = {"estimate": iqm(values),
                                         "ci95": bootstrap_iqm(values, args.bootstrap, rng)}
        for challenger, baseline in (("huber", "mse"), ("mean_ce", "huber"), ("c51", "mean_ce")):
            key = f"{challenger}_over_{baseline}"
            aggregate["probability_of_improvement"][key] = {
                "estimate": poi(arrays[challenger], arrays[baseline]),
                "ci95": bootstrap_poi(arrays[challenger], arrays[baseline], args.bootstrap, rng)}
        result["aggregate"][subset_name] = aggregate
    out = ROOT / "outputs/robust_final_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
