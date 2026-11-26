#!/usr/bin/env python3
"""汇总 E1 的 500k 起飞成功率与首次到达阈值时间。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
from tensorboard.util.tensor_util import make_ndarray


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/factorial_e1"
METHODS = ("mse", "huber", "cat_huber", "mean_ce")


def stage(method: str, seed: int):
    if method == "cat_brier":
        return "factorial-e1-brier-humanoid-walk-500k"
    if method != "cat_huber" and seed <= 2:
        return "mechanism-gap2-early50k"
    return "factorial-e1-humanoid-walk-500k"


def eval_curve(method: str, seed: int):
    prefix = f"{stage(method, seed)}__dm_control_humanoid-walk-v0__{method}__seed{seed}__*"
    found = list((ROOT / "outputs/runs").glob(prefix))
    if len(found) != 1:
        raise FileNotFoundError(f"Expected one run for {prefix}, found {found}")
    run_dir = found[0]
    config = json.loads((run_dir / "config.json").read_text())
    if (config["total_timesteps"] != 500_001 or config["num_envs"] != 8 or
            config["gamma"] != 0.975 or config["policy_noise"] != 0.0 or
            config["eval_frequency"] != 50_000):
        raise ValueError(f"Mismatched E1 protocol: {run_dir}")
    events = list(run_dir.glob("events.out.tfevents.*"))
    if len(events) != 1:
        raise FileNotFoundError(f"Expected one TensorBoard event file in {run_dir}")
    curve = {}
    for event in EventFileLoader(str(events[0])).Load():
        if not event.HasField("summary"):
            continue
        for value in event.summary.value:
            if value.tag == "eval/mean_return":
                curve[event.step] = (float(make_ndarray(value.tensor)) if value.HasField("tensor")
                                     else float(value.simple_value))
    return run_dir, curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=float, default=200.0)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    rows, missing = [], []
    for method in METHODS:
        for seed in range(10):
            try:
                run_dir, curve = eval_curve(method, seed)
            except FileNotFoundError:
                missing.append(f"{method} seed{seed}")
                continue
            if 500_000 not in curve:
                missing.append(f"{method} seed{seed}: no 500k eval")
                continue
            first = next((step for step, score in sorted(curve.items())
                          if step <= 500_000 and score > args.threshold), None)
            # 至少两个相邻 50k 评估均达标，作为探索性稳健起飞定义。
            sustained = next((step for step in range(50_000, 500_000, 50_000)
                              if curve.get(step, float("-inf")) > args.threshold and
                              curve.get(step + 50_000, float("-inf")) > args.threshold), None)
            rows.append({"method": method, "seed": seed, "run_dir": str(run_dir),
                         "return_500k": curve[500_000], "success_500k": int(curve[500_000] > args.threshold),
                         "first_crossing_step": first, "two_consecutive_step": sustained})
    if missing and not args.allow_partial:
        raise RuntimeError(f"E1 incomplete; use --allow-partial to inspect: {missing}")
    summary = {"threshold": args.threshold, "missing": missing, "methods": {}}
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        crossings = [r["first_crossing_step"] for r in selected if r["first_crossing_step"] is not None]
        summary["methods"][method] = {
            "n_complete": len(selected), "success_500k": sum(r["success_500k"] for r in selected),
            "return_500k_mean": mean(r["return_500k"] for r in selected) if selected else None,
            "first_crossing_median_among_crossers": median(crossings) if crossings else None,
            "first_crossing_steps": crossings,
        }
    OUT.mkdir(parents=True, exist_ok=True)
    if rows:
        with (OUT / "takeoff_runs.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / "takeoff_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
