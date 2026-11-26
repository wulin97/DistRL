#!/usr/bin/env python3
"""检查 H1-Run seed 2 在后期的训练 episode 与 100k 评估轨迹。"""
from pathlib import Path
from statistics import mean

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray


root = Path(__file__).resolve().parents[1]
for method in ("mean_ce", "c51"):
    run = next((root / "outputs/runs").glob(f"confirmatory-h1-3__h1hand-run-v0__{method}__seed2__*"))
    event_file = next(run.glob("events.out.tfevents.*"))
    values = {tag: [] for tag in ("train/episodic_length", "train/episodic_return", "eval/mean_return")}
    for event in EventFileLoader(str(event_file)).Load():
        if not event.HasField("summary"):
            continue
        for item in event.summary.value:
            if item.tag in values:
                number = float(make_ndarray(item.tensor)) if item.HasField("tensor") else float(item.simple_value)
                values[item.tag].append((event.step, number))
    print(f"\n{method} seed 2")
    print("eval >= 1M:", [(step, round(value, 1)) for step, value in values["eval/mean_return"] if step >= 1_000_000])
    for start in range(1_000_000, 2_000_000, 100_000):
        end = start + 100_000
        lengths = [v for step, v in values["train/episodic_length"] if start <= step < end]
        returns = [v for step, v in values["train/episodic_return"] if start <= step < end]
        print(f"{start}-{end}: episodes={len(lengths)} short={sum(x < 1000 for x in lengths)/len(lengths):.3f} "
              f"length={mean(lengths):.1f} train_return={mean(returns):.1f}")
