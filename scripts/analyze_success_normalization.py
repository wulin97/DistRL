#!/usr/bin/env python3
"""E0 分组 gap、H1 官方 success_bar 归一化与 IQM 差值区间。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from summarize_robust_final import ROOT, iqm, load_scores, poi


METHODS = ("mse", "huber", "mean_ce", "c51")
GAPS = (("huber", "mse"), ("mean_ce", "huber"), ("c51", "mean_ce"))
GROUPS = {"all12": tuple(range(12)), "dmc6": tuple(range(6)), "h1_6": tuple(range(6, 12))}
SUCCESS_BAR = {
    "h1hand-run-v0": 700,
    "h1hand-pole-v0": 700,
    "h1hand-sit_simple-v0": 750,
    "h1hand-slide-v0": 700,
    "h1hand-stand-v0": 800,
    "h1hand-walk-v0": 700,
}
SOURCE_COMMIT = "cb1189039151c8aadaaa987b442da54383c87fab"
REPETITIONS = 10_000
SEED = 20261029


def bootstrap_iqm_and_gaps(arrays, rng):
    """任务固定；每任务内独立抽取训练 seed，绝不重采样 30 个 episode。"""
    n_seeds, n_tasks = next(iter(arrays.values())).shape
    estimates = {method: np.empty(REPETITIONS) for method in METHODS}
    for repetition in range(REPETITIONS):
        for method in METHODS:
            indices = rng.integers(0, n_seeds, size=(n_seeds, n_tasks))
            sample = np.take_along_axis(arrays[method], indices, axis=0)
            estimates[method][repetition] = iqm(sample)
    method_ci = {method: np.quantile(values, [0.025, 0.975]).tolist()
                 for method, values in estimates.items()}
    gap_ci = {f"{a}_minus_{b}": np.quantile(estimates[a] - estimates[b], [0.025, 0.975]).tolist()
              for a, b in GAPS}
    return method_ci, gap_ci


def main():
    tasks, raw = load_scores()
    existing = json.loads((ROOT / "outputs/robust_final_eval/summary.json").read_text())
    if list(tasks) != existing["tasks"] or set(tasks[6:]) != set(SUCCESS_BAR):
        raise ValueError("Task list differs from E0 or official H1 success-bar mapping")
    divisor = np.array([1000.0 if task not in SUCCESS_BAR else SUCCESS_BAR[task] for task in tasks])
    scales = {"divide_1000": np.full(len(tasks), 1000.0),
              "h1_success_bar": divisor}
    result = {
        "source": "outputs/robust_final_eval/summary.json",
        "protocol": {"run_unit": "30-reset mean per training seed", "fixed_tasks": True,
                     "bootstrap": "independent method/seed resampling within each fixed task, percentile 95%",
                     "bootstrap_repetitions": REPETITIONS, "bootstrap_seed": SEED,
                     "success_normalization": "DMC: return/1000; H1: return/success_bar; no clipping or random-score subtraction",
                     "official_humanoid_bench_commit": SOURCE_COMMIT},
        "success_bars": SUCCESS_BAR,
        "scales": {},
    }
    for scale_name, denominators in scales.items():
        normalized = {method: values / denominators[None, :] for method, values in raw.items()}
        group_results = {}
        for group_name, positions in GROUPS.items():
            arrays = {method: values[:, positions] for method, values in normalized.items()}
            rng = np.random.default_rng(SEED + list(scales).index(scale_name) * 100 +
                                        list(GROUPS).index(group_name))
            method_ci, gap_ci = bootstrap_iqm_and_gaps(arrays, rng)
            gap_poi = {}
            for challenger, baseline in GAPS:
                key = f"{challenger}_over_{baseline}"
                estimate = poi(arrays[challenger], arrays[baseline])
                original = existing["aggregate"][group_name]["probability_of_improvement"][key]
                if not np.isclose(estimate, original["estimate"], atol=1e-12):
                    raise AssertionError(f"PoI changed under positive task-wise rescaling: {group_name} {key}")
                gap_poi[key] = original
            group_results[group_name] = {
                "iqm": {method: {"estimate": iqm(arrays[method]), "ci95": method_ci[method]}
                        for method in METHODS},
                "iqm_differences": {
                    f"{a}_minus_{b}": {"estimate": iqm(arrays[a]) - iqm(arrays[b]),
                                       "ci95": gap_ci[f"{a}_minus_{b}"]}
                    for a, b in GAPS},
                "probability_of_improvement": gap_poi,
            }
        result["scales"][scale_name] = group_results
    out = ROOT / "outputs/robust_final_eval/normalization_sensitivity.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({name: {group: {"iqm": data["iqm"],
                                     "iqm_differences": data["iqm_differences"]}
                             for group, data in groups.items()}
                      for name, groups in result["scales"].items()}, indent=2))


if __name__ == "__main__":
    main()
