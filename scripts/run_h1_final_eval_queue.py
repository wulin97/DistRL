#!/usr/bin/env python3
"""H1 六任务 72 个最终模型的配对执行评估；可从已完成的模型续跑。"""
from __future__ import annotations

import sys

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from evaluate_final_policy_pair import H1_TASKS, METHODS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/launcher_logs/h1_final_policy_pair"
RESULTS = ROOT / "outputs/mechanism_followup/final_policy_pair"
PYTHON = Path(os.environ.get("H1_PYTHON", sys.executable))


def jobs():
    # 先配对完成最关键的 MeanCE/C51，再补齐标量参照；先看差距大的任务。
    order = ("h1hand-run-v0", "h1hand-pole-v0", "h1hand-slide-v0",
             "h1hand-walk-v0", "h1hand-stand-v0", "h1hand-sit_simple-v0")
    assert set(order) == set(H1_TASKS)
    assert set(METHODS) == {"mse", "huber", "mean_ce", "c51"}
    result = []
    for env_id in order:
        for seed in (0, 1, 2):
            for method in ("mean_ce", "c51", "mse", "huber"):
                label = f"{env_id}__{method}__seed{seed}"
                command = [str(PYTHON), "-u", "scripts/evaluate_final_policy_pair.py",
                           "--env-id", env_id, "--method", method, "--seed", str(seed)]
                result.append({"label": label, "env_id": env_id, "method": method,
                               "seed": seed, "command": command})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    queue = jobs()
    if args.dry_run:
        print(json.dumps(queue, indent=2))
        return
    if args.max_parallel < 1:
        raise ValueError("max-parallel must be positive")
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != queue:
            raise RuntimeError("Existing manifest differs from this queue")
    else:
        manifest.write_text(json.dumps(queue, indent=2))
    completed = []
    pending = []
    for job in queue:
        summary = RESULTS / job["env_id"] / f"{job['method']}__seed{job['seed']}" / "summary.json"
        (completed if summary.is_file() else pending).append(job)
    running = {}
    failed = []
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="1")
    while pending or running:
        for label, entry in list(running.items()):
            code = entry["process"].poll()
            if code is None:
                continue
            entry["handle"].close()
            (completed if code == 0 else failed).append(entry["job"])
            del running[label]
            print(f"结束 {label} exit={code}", flush=True)
        while pending and len(running) < args.max_parallel:
            job = pending.pop(0)
            log = OUT / f"{job['label']}.log"
            handle = log.open("a")
            process = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            running[job["label"]] = {"process": process, "handle": handle, "job": job}
            print(f"启动 {job['label']} pid={process.pid}", flush=True)
        state = {"total": len(queue), "completed": [job["label"] for job in completed],
                 "failed": [job["label"] for job in failed],
                 "pending": [job["label"] for job in pending],
                 "running": {label: entry["process"].pid for label, entry in running.items()},
                 "max_parallel": args.max_parallel, "updated_at": time.time()}
        temp = OUT / "state.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(OUT / "state.json")
        if pending or running:
            time.sleep(10)
    print(f"H1 完成 {len(completed)}/{len(queue)}，失败 {len(failed)}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
