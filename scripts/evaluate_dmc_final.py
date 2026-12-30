#!/usr/bin/env python3
"""用固定 reset seeds 对 DMC 确认实验最终 actor 做确定性复评。"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import torch

from measure_mechanisms import ROOT, load_checkpoint, make_env, tensor


TASKS = (
    "dm_control/dog-run-v0", "dm_control/dog-stand-v0",
    "dm_control/dog-trot-v0", "dm_control/dog-walk-v0",
    "dm_control/humanoid-run-v0", "dm_control/humanoid-walk-v0",
)
METHODS = ("mse", "huber", "mean_ce", "c51")
OUT = ROOT / "outputs/robust_final_eval/dmc"


def checkpoint_path(env_id: str, method: str, seed: int) -> Path:
    if method == "hl_gauss":
        if env_id not in ("dm_control/dog-run-v0", "dm_control/humanoid-run-v0"):
            raise ValueError(f"No E2 HL-Gauss run planned for {env_id}")
        stage = "factorial-e2-hl-gauss-2m"
    elif method == "cat_huber":
        stage = "factorial-e1-dmc-cat-huber-2m"
    else:
        stage = "confirmatory-core3" if env_id == "dm_control/dog-run-v0" else "confirmatory-dmc3"
    safe_env = env_id.replace("/", "_")
    pattern = f"{stage}__{safe_env}__{method}__seed{seed}__*"
    found = [p / "step_002000000.pt" for p in (ROOT / "outputs/checkpoints").glob(pattern)]
    complete = [p for p in found if p.is_file()]
    if len(complete) != 1:
        raise FileNotFoundError(f"Expected one checkpoint for {pattern}, found {complete}")
    return complete[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", required=True, choices=TASKS)
    parser.add_argument("--method", required=True, choices=(*METHODS, "hl_gauss", "cat_huber"))
    parser.add_argument("--seed", required=True, type=int, choices=(0, 1, 2))
    parser.add_argument("--episodes", type=int, default=30)
    args = parser.parse_args()
    if args.episodes != 30:
        raise ValueError("E0 protocol fixes exactly 30 reset seeds")
    torch.set_num_threads(1)
    checkpoint = checkpoint_path(args.env_id, args.method, args.seed)
    env = make_env(args.env_id, args.seed, 0, False, "", evaluation=True)()
    rows = []
    try:
        actor, _, _, _ = load_checkpoint(env, checkpoint, torch.device("cpu"))
        for episode_index in range(args.episodes):
            reset_seed = 30_000 + episode_index
            observation, _ = env.reset(seed=reset_seed)
            total, length = 0.0, 0
            while True:
                with torch.no_grad():
                    action = actor(tensor(observation, torch.device("cpu"))[None]).numpy()[0]
                observation, reward, terminated, truncated, _ = env.step(action)
                total += float(reward)
                length += 1
                if terminated or truncated:
                    rows.append({"env_id": args.env_id, "method": args.method,
                                 "seed": args.seed, "reset_seed": reset_seed,
                                 "return": total, "length": length,
                                 "terminated": int(terminated), "truncated": int(truncated)})
                    break
    finally:
        env.close()
    summary = {"env_id": args.env_id, "method": args.method, "seed": args.seed,
               "checkpoint": str(checkpoint), "episodes": len(rows),
               "deterministic_return_mean": mean(r["return"] for r in rows),
               "deterministic_return_sd": stdev(r["return"] for r in rows),
               "deterministic_length_mean": mean(r["length"] for r in rows)}
    base_out = (ROOT / "outputs/robust_final_eval/e2" if args.method == "hl_gauss" else OUT)
    out = base_out / args.env_id.replace("/", "_") / f"{args.method}__seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "episodes.tmp").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "episodes.tmp").replace(out / "episodes.csv")
    (out / "summary.tmp").write_text(json.dumps(summary, indent=2))
    (out / "summary.tmp").replace(out / "summary.json")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
