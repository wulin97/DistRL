#!/usr/bin/env python3
"""支撑裁剪诊断：从主矩阵训练日志读取 C51 / MeanCE 的边界统计（只读，不训练）。

标签（训练时每 100 步在 replay 批次上记录）：
  categorical/projection_mean_bias   mean(vᵀm − y)：C51 为投影目标均值相对未裁剪标量目标的偏移；MeanCE 为 clip(y) − y
  support/c51_upper_clipped_mass     C51 目标中落在上边界（含等于端点）的概率质量
  support/scalar_above_fraction      标量目标 ≥ 上端点的比例
输出每个任务 × 方法、按训练阶段（0–0.5M、0.5–1M、1–1.5M、1.5–2M）的 seed 均值，以及全程最大值。
"""
import json
import sys
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.util.tensor_util import make_ndarray

ROOT = Path(__file__).resolve().parents[1]
TAGS = ("categorical/projection_mean_bias", "support/c51_upper_clipped_mass", "support/scalar_above_fraction",
        "support/c51_lower_clipped_mass", "support/scalar_below_fraction")
BINS = ((0, 500_000), (500_000, 1_000_000), (1_000_000, 1_500_000), (1_500_000, 2_000_001))


def read(run: Path):
    out = {t: [] for t in TAGS}
    (path,) = run.glob("events.out.tfevents.*")
    for rec in RawEventFileLoader(str(path)).Load():
        if not any(t.encode() in rec for t in TAGS):
            continue
        ev = Event.FromString(rec)
        for v in ev.summary.value:
            if v.tag in out:
                out[v.tag].append((ev.step, float(make_ndarray(v.tensor)) if v.HasField("tensor") else v.simple_value))
    return {t: np.array(v) for t, v in out.items()}


def main():
    cache = json.loads((ROOT / "aaa_latex/mlj_latex/learning_curve_data.json").read_text())
    res = {}
    for task, methods in cache.items():
        for m in ("c51", "mean_ce"):
            per_seed = []
            for r in methods[m]:
                d = read(ROOT / r["run"])
                row = {}
                for t, arr in d.items():
                    if len(arr) == 0:
                        continue
                    row[t] = {"bins": [float(arr[(arr[:, 0] >= a) & (arr[:, 0] < b), 1].mean()) for a, b in BINS],
                              "max": float(arr[:, 1].max()), "min": float(arr[:, 1].min()),
                              "max_abs": float(np.abs(arr[:, 1]).max()), "n": int(len(arr)),
                              "n_exact_zero": int((arr[:, 1] == 0).sum()), "n_positive": int((arr[:, 1] > 0).sum())}
                per_seed.append(row)
            res[f"{task}|{m}"] = per_seed
            print(task, m, "done", flush=True)
    (ROOT / "outputs/support_clipping_diagnostic_v2.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
