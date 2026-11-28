#!/usr/bin/env python3
"""从 TensorBoard 事件文件读取评估曲线并计算 AUC（与论文 E1 相同：50k–500k 梯形积分 / 450k）。

  python experiments/online_tests/curves.py            # 汇总所有已完成 job，写 appg_results/curves.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "appg_results"
GRID = list(range(50_000, 500_001, 50_000))
GRID_100K = list(range(100_000, 500_001, 100_000))  # 论文中 Humanoid-Run / H1-Slide 的口径
GRID_1M = list(range(100_000, 1_000_001, 100_000))   # x_trunk（1M 预算）的口径


def eval_curve(run_dir: Path) -> dict[int, float]:
    acc = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    acc.Reload()
    if "eval/mean_return" not in acc.Tags().get("scalars", []):
        return {}
    return {e.step: e.value for e in acc.Scalars("eval/mean_return")}


def auc(curve: dict[int, float], grid=GRID) -> float:
    if not all(s in curve for s in grid):
        return math.nan
    return sum((curve[a] + curve[b]) * (b - a) / 2 for a, b in zip(grid[:-1], grid[1:])) / (grid[-1] - grid[0])


def summarize() -> dict:
    out = {}
    for f in sorted((RES / "done").glob("*.json")):
        rec = json.loads(f.read_text())
        run_dir = Path(rec["run_dir"])
        if not run_dir.is_absolute():
            run_dir = ROOT / run_dir
        if not run_dir.exists():  # 包被移动过：按目录名在 outputs/runs 下找
            run_dir = ROOT / "outputs" / "runs" / run_dir.name
        curve = eval_curve(run_dir)
        out[rec["id"]] = {"job": rec["job"], "run_dir": run_dir.name, "curve": {str(k): v for k, v in sorted(curve.items())},
                          "auc_50k_500k": auc(curve), "auc_100k_500k": auc(curve, GRID_100K), "auc_100k_1m": auc(curve, GRID_1M), "final_return": curve.get(500_001, math.nan),
                          "takeoff_200": curve.get(500_000, math.nan) > 200}
    return out


if __name__ == "__main__":
    data = summarize()
    (RES / "curves.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {RES / 'curves.json'} ({len(data)} runs)")
