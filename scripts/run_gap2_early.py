#!/usr/bin/env python3
"""Humanoid-Walk Gap 2 早期 9-run 队列：仅用指定 GPU，双进程上限。"""
from __future__ import annotations

import sys

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/launcher_logs/mechanism_gap2_early50k"
STAGE = "mechanism-gap2-early50k"
PROJECT = "return-decomp-mechanism-probes-v1"
PYTHON = Path(os.environ.get("PYTHON", sys.executable))


def jobs():
    result = []
    for seed in range(3):
        for method in ("mean_ce", "huber", "mse"):
            label = f"humanoid-walk__{method}__seed{seed}"
            command = [str(PYTHON), "-u", "train.py", "--env-id", "dm_control/humanoid-walk-v0",
                       "--critic-variant", method, "--seed", str(seed),
                       "--total-timesteps", "500001", "--num-envs", "8", "--gamma", "0.975",
                       "--v-min", "-10", "--v-max", "40", "--num-atoms", "51",
                       "--experiment-stage", STAGE, "--wandb-project-name", PROJECT,
                       "--track", "--save-model", "--save-frequency", "50000",
                       "--eval-frequency", "50000"]
            result.append({"label": label, "command": command})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    queue = jobs()
    if args.dry_run:
        print(json.dumps(queue, indent=2))
        return
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    if args.max_parallel < 1:
        raise ValueError("max-parallel must be positive")
    OUT.mkdir(parents=True, exist_ok=True)
    # 清单独占创建，防止无意启动第二个相同队列。
    with (OUT / "manifest.json").open("x") as handle:
        json.dump(queue, handle, indent=2)
    pending = list(queue)
    running = {}
    results = []
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), CUDA_DEVICE_ORDER="PCI_BUS_ID",
               MUJOCO_EGL_DEVICE_ID=str(args.gpu), MUJOCO_GL="egl", JAX_PLATFORMS="cpu",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1")
    while pending or running:
        for label, entry in list(running.items()):
            code = entry["process"].poll()
            if code is None:
                continue
            entry["handle"].close()
            results.append({"label": label, "exit_code": code, "gpu": args.gpu,
                            "ended_at": time.time()})
            del running[label]
            print(f"结束 {label} exit={code}", flush=True)
        while pending and len(running) < args.max_parallel:
            job = pending.pop(0)
            handle = (OUT / f"{job['label']}.log").open("x")
            process = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            running[job["label"]] = {"process": process, "handle": handle}
            print(f"启动 {job['label']} gpu={args.gpu} pid={process.pid}", flush=True)
            # 避免 MuJoCo/JAX 同时初始化造成不必要的显存峰值。
            time.sleep(20)
        state = {"stage": STAGE, "gpu": args.gpu, "max_parallel": args.max_parallel,
                 "pending": [job["label"] for job in pending],
                 "running": {label: item["process"].pid for label, item in running.items()},
                 "results": results, "updated_at": time.time()}
        temp = OUT / "state.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(OUT / "state.json")
        if pending or running:
            time.sleep(5)
    failures = [r for r in results if r["exit_code"] != 0]
    print(f"完成 {len(results)-len(failures)}/{len(queue)}；失败 {len(failures)}", flush=True)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
