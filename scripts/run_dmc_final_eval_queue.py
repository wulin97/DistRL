#!/usr/bin/env python3
"""E0：DMC 72 个最终模型的 30-reset 确定性复评队列。"""
from __future__ import annotations

import sys

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from evaluate_dmc_final import METHODS, OUT as RESULTS, TASKS


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/launcher_logs/e0_dmc_final_eval"
PYTHON = Path(os.environ.get("PYTHON", sys.executable))


def jobs():
    result = []
    for env_id in TASKS:
        for seed in (0, 1, 2):
            for method in METHODS:
                label = f"{env_id.replace('/', '_')}__{method}__seed{seed}"
                result.append({"label": label, "env_id": env_id, "method": method, "seed": seed,
                               "command": [str(PYTHON), "-u", "scripts/evaluate_dmc_final.py",
                                           "--env-id", env_id, "--method", method, "--seed", str(seed)]})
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
    if args.max_parallel < 1 or not PYTHON.is_file():
        raise ValueError("max-parallel must be positive and rl Python must exist")
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != queue:
            raise RuntimeError("Existing E0 manifest differs")
    else:
        manifest.write_text(json.dumps(queue, indent=2))
    completed, pending = [], []
    for job in queue:
        summary = RESULTS / job["env_id"].replace("/", "_") / f"{job['method']}__seed{job['seed']}" / "summary.json"
        (completed if summary.is_file() else pending).append(job)
    running, failed = {}, []
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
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
            handle = (OUT / f"{job['label']}.log").open("a")
            process = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            running[job["label"]] = {"job": job, "process": process, "handle": handle}
            print(f"启动 {job['label']} pid={process.pid}", flush=True)
        state = {"total": len(queue), "completed": [j["label"] for j in completed],
                 "failed": [j["label"] for j in failed], "pending": [j["label"] for j in pending],
                 "running": {label: e["process"].pid for label, e in running.items()},
                 "max_parallel": args.max_parallel, "updated_at": time.time()}
        temp = OUT / "state.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(OUT / "state.json")
        if pending or running:
            time.sleep(10)
    print(f"E0 完成 {len(completed)}/{len(queue)}，失败 {len(failed)}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
