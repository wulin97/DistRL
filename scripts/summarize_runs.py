#!/usr/bin/env python3
"""从本地 TensorBoard 事件文件快速汇总 matched experiment matrix。"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from collections import defaultdict
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def normalized_auc(points: list[tuple[int, float]]) -> float:
    """计算首末评估点之间的梯形积分均值。"""
    area = sum(
        0.5 * (points[index - 1][1] + points[index][1]) * (points[index][0] - points[index - 1][0])
        for index in range(1, len(points))
    )
    return area / (points[-1][0] - points[0][0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("outputs/runs"))
    parser.add_argument("--stage", default="pilot")
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    pattern = str(args.root / f"{args.stage}__*/config.json")
    for config_path_text in sorted(glob.glob(pattern)):
        config_path = Path(config_path_text)
        config = json.loads(config_path.read_text())
        event_path = next(config_path.parent.glob("events.out.tfevents.*"))
        events = EventAccumulator(str(event_path), size_guidance={"scalars": 0})
        events.Reload()
        if "eval/mean_return" not in events.Tags()["scalars"]:
            continue

        points = [(item.step, item.value) for item in events.Scalars("eval/mean_return")]
        row = {
            "env": config["env_id"],
            "variant": config["critic_variant"],
            "seed": config["seed"],
            "final": points[-1][1],
            "peak": max(value for _, value in points),
            "auc": normalized_auc(points),
            "last_step": points[-1][0],
            "num_evals": len(points),
            "events": events,
        }
        rows.append(row)
        print(
            f"RUN {row['env']:28s} {row['variant']:8s} seed={row['seed']} "
            f"final={row['final']:9.2f} peak={row['peak']:9.2f} "
            f"auc={row['auc']:9.2f} last={row['last_step']}"
        )

    by_env: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_env[str(row["env"])].append(row)

    variants = ["mse", "mse_clip", "huber", "mean_ce", "c51"]
    for env, env_rows in sorted(by_env.items()):
        print(f"\nSUMMARY {env}")
        means: dict[str, tuple[float, float]] = {}
        for variant in variants:
            selected = [row for row in env_rows if row["variant"] == variant]
            finals = [float(row["final"]) for row in selected]
            aucs = [float(row["auc"]) for row in selected]
            means[variant] = (statistics.mean(finals), statistics.mean(aucs))
            print(
                f"  {variant:8s} final={statistics.mean(finals):9.2f} +/- {statistics.stdev(finals):8.2f} "
                f"auc={statistics.mean(aucs):9.2f} +/- {statistics.stdev(aucs):8.2f}"
            )

        print("GAPS")
        for left, right in [
            ("mse", "huber"),
            ("mse_clip", "huber"),
            ("huber", "mean_ce"),
            ("mean_ce", "c51"),
        ]:
            print(
                f"  {left}->{right}: final={means[right][0] - means[left][0]:+.2f}, "
                f"auc={means[right][1] - means[left][1]:+.2f}"
            )

        print("DIAGNOSTICS")
        for variant, tag in [
            ("mse_clip", "critic/output_clip_fraction_cumulative"),
            ("mean_ce", "support/scalar_above_fraction"),
            ("c51", "support/c51_upper_clipped_mass"),
        ]:
            selected = [row for row in env_rows if row["variant"] == variant]
            values = [row["events"].Scalars(tag)[-1].value for row in selected]
            print(f"  {variant:8s} {tag} mean={statistics.mean(values):.6f} values={values}")


if __name__ == "__main__":
    main()
