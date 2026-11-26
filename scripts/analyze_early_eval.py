#!/usr/bin/env python3
"""只读现有 Humanoid-Walk TensorBoard 评估曲线，定位 500k 前的起飞时间。"""
import csv
from pathlib import Path
from statistics import mean, stdev

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray


root = Path(__file__).resolve().parents[1]
rows = []
for method in ("mse", "huber", "mean_ce", "c51"):
    for seed in (0, 1, 2):
        runs = list((root / "outputs/runs").glob(
            f"confirmatory-dmc3__dm_control_humanoid-walk-v0__{method}__seed{seed}__*"))
        if len(runs) != 1:
            raise RuntimeError((method, seed, len(runs)))
        event_file = next(runs[0].glob("events.out.tfevents.*"))
        for event in EventFileLoader(str(event_file)).Load():
            if event.step > 500_000:
                break
            if not event.HasField("summary"):
                continue
            for value in event.summary.value:
                if value.tag == "eval/mean_return":
                    score = float(make_ndarray(value.tensor)) if value.HasField("tensor") else float(value.simple_value)
                    rows.append({"method": method, "seed": seed, "step": event.step, "eval_mean_return": score})
        print(f"loaded {method} seed={seed}", flush=True)
output = root / "outputs/mechanism_pilot/humanoid_walk_early_eval.csv"
with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for step in (100_000, 200_000, 300_000, 400_000, 500_000):
    print(f"step {step}")
    for method in ("mse", "huber", "mean_ce", "c51"):
        scores = [r["eval_mean_return"] for r in rows if r["step"] == step and r["method"] == method]
        print(f"  {method:7} {mean(scores):.1f}±{stdev(scores):.1f}")
print(output)
