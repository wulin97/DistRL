#!/usr/bin/env python3
"""读取训练 event 的 episode 长度/回报，报告短 episode 代理，非精确 termination 标志。"""
from __future__ import annotations

import csv
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray


ROOT = Path(__file__).resolve().parents[1]
TASKS = (("dm_control/humanoid-walk-v0", "confirmatory-dmc3"), ("h1hand-run-v0", "confirmatory-h1-3"))
WINDOWS = ((0, 500_000), (500_000, 1_000_000), (1_000_000, 1_500_000), (1_500_000, 2_000_001))


def get_events(path):
    values = {"train/episodic_length": [], "train/episodic_return": []}
    for event in EventFileLoader(str(path)).Load():
        if not event.HasField("summary"):
            continue
        for value in event.summary.value:
            if value.tag in values:
                number = float(make_ndarray(value.tensor)) if value.HasField("tensor") else float(value.simple_value)
                values[value.tag].append((event.step, number))
    return values


def main():
    output = ROOT / "outputs/mechanism_pilot/episode_log_summary.csv"
    rows = []
    for env_id, stage in TASKS:
        safe_env = env_id.replace("/", "_")
        for method in ("mse", "huber", "mean_ce", "c51"):
            for seed in (0, 1, 2):
                run_dirs = list((ROOT / "outputs/runs").glob(f"{stage}__{safe_env}__{method}__seed{seed}__*"))
                if len(run_dirs) != 1:
                    raise RuntimeError((stage, env_id, method, seed, len(run_dirs)))
                events = list(run_dirs[0].glob("events.out.tfevents.*"))
                if len(events) != 1:
                    raise RuntimeError((run_dirs[0], len(events)))
                data = get_events(events[0])
                for start, end in WINDOWS:
                    lengths = [value for step, value in data["train/episodic_length"] if start <= step < end]
                    returns = [value for step, value in data["train/episodic_return"] if start <= step < end]
                    if not lengths:
                        raise RuntimeError(f"no episodes {run_dirs[0]} {start}:{end}")
                    rows.append({"env_id": env_id, "method": method, "seed": seed,
                                 "window_start": start, "window_end": end, "episodes_logged": len(lengths),
                                 "mean_episode_length": sum(lengths) / len(lengths),
                                 "short_episode_frac_lt_1000": sum(x < 1000 for x in lengths) / len(lengths),
                                 "mean_training_episode_return": sum(returns) / len(returns) if returns else float("nan"),
                                 "return_events": len(returns)})
                print(f"loaded {env_id} {method} seed={seed}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(output, flush=True)


if __name__ == "__main__":
    main()
