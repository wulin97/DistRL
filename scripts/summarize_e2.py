#!/usr/bin/env python3
"""汇总两任务 MeanCE/HL-Gauss/C51 的同协议 30-reset 回报。"""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/robust_final_eval"
TASKS = ("dm_control/humanoid-run-v0", "dm_control/dog-run-v0")
METHODS = ("mean_ce", "hl_gauss", "c51")


def main():
    result = {}
    for task in TASKS:
        by_method = {}
        for method in METHODS:
            base = OUT / ("e2" if method == "hl_gauss" else "dmc") / task.replace("/", "_")
            scores = []
            for seed in range(3):
                path = base / f"{method}__seed{seed}" / "summary.json"
                row = json.loads(path.read_text())
                if row["episodes"] != 30:
                    raise ValueError(f"Expected 30-reset result: {path}")
                scores.append(row["deterministic_return_mean"])
            by_method[method] = {"seed_means": scores, "mean": mean(scores), "sd": stdev(scores)}
        result[task] = {"methods": by_method,
                        "hl_minus_mean_ce": by_method["hl_gauss"]["mean"] - by_method["mean_ce"]["mean"],
                        "c51_minus_hl": by_method["c51"]["mean"] - by_method["hl_gauss"]["mean"]}
    (OUT / "e2_comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
