#!/usr/bin/env python3
"""E1/E2/E3 训练队列；每卡限制并发，已完成 run 可跳过后续重启。"""
from __future__ import annotations

import sys

import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from replication_reuse import reusable_run


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", sys.executable))
H1_PYTHON = Path(os.environ.get("H1_PYTHON", sys.executable))
PROJECT = "return-decomp-factorial-v1"


def jobs(phase: str):
    if phase == "e1":
        stage = "factorial-e1-humanoid-walk-500k"
        specs = [("dm_control/humanoid-walk-v0", "cat_huber", seed) for seed in range(10)]
        specs += [("dm_control/humanoid-walk-v0", method, seed)
                  for seed in range(3, 10) for method in ("mse", "huber", "mean_ce")]
        steps, eval_frequency, save_frequency = 500_001, 50_000, 50_000
        policy_noise = 0.0
        python = PYTHON
        track = True
    elif phase == "e1_brier":
        stage = "factorial-e1-brier-humanoid-walk-500k"
        specs = [("dm_control/humanoid-walk-v0", "cat_brier", seed) for seed in range(10)]
        steps, eval_frequency, save_frequency = 500_001, 50_000, 50_000
        policy_noise = 0.0
        python = PYTHON
        track = True
    elif phase == "e2":
        stage = "factorial-e2-hl-gauss-2m"
        specs = [(env_id, "hl_gauss", seed)
                 for env_id in ("dm_control/humanoid-run-v0", "dm_control/dog-run-v0")
                 for seed in range(3)]
        steps, eval_frequency, save_frequency = 2_000_001, 100_000, 500_000
        policy_noise = 0.0
        python = PYTHON
        track = True
    elif phase == "e1_h1":
        stage = "factorial-e1-h1-cat-huber-2m"
        specs = [(env_id, "cat_huber", seed)
                 for env_id in ("h1hand-run-v0", "h1hand-slide-v0") for seed in range(3)]
        steps, eval_frequency, save_frequency = 2_000_001, 100_000, 500_000
        policy_noise = 0.0
        python = H1_PYTHON
        track = False
    elif phase in {"e1_dmc_2m", "e1_h1_2m"}:
        # the Cat-Huber rung of the main attribution on the remaining tasks
        dmc = phase == "e1_dmc_2m"
        stage = "factorial-e1-dmc-cat-huber-2m" if dmc else "factorial-e1-h1-cat-huber-2m"
        env_ids = ([f"dm_control/{task}-v0" for task in ("dog-run", "dog-stand", "dog-trot", "dog-walk",
                                                          "humanoid-run", "humanoid-walk")] if dmc
                   else [f"h1hand-{task}-v0" for task in ("pole", "sit_simple", "stand", "walk")])
        specs = [(env_id, "cat_huber", seed) for env_id in env_ids for seed in range(3)]
        steps, eval_frequency, save_frequency = 2_000_001, 100_000, 500_000
        policy_noise = 0.0
        python = PYTHON if dmc else H1_PYTHON
        track = False
    elif phase == "e3":
        stage = "factorial-e3-policy-noise-02"
        specs = [(env_id, method, seed)
                 for env_id in ("dm_control/humanoid-walk-v0", "dm_control/humanoid-run-v0",
                                "dm_control/dog-run-v0")
                 for method in ("mse", "huber", "mean_ce", "c51") for seed in range(3)]
        steps, eval_frequency, save_frequency = 2_000_001, 100_000, 500_000
        policy_noise = 0.2
        python = PYTHON
        track = True
    elif phase == "p_paths":
        stage = "factorial-gradient-paths-500k"
        specs = [("dm_control/humanoid-walk-v0", method, seed)
                 for seed in range(10)
                 for method in ("p1_ce_aux", "p1_huber_aux", "p2_split")]
        steps, eval_frequency, save_frequency = 500_001, 50_000, 50_000
        policy_noise = 0.0
        python = PYTHON
        track = True
    elif phase in {"rep_dmc", "rep_h1", "rep_dmc5", "rep_h15"}:
        env_id = ("dm_control/humanoid-run-v0" if phase in {"rep_dmc", "rep_dmc5"}
                  else "h1hand-slide-v0")
        stage = {
            "rep_dmc": "replication-dmc-humanoid-run-500k",
            "rep_h1": "replication-h1-slide-500k",
            "rep_dmc5": "replication-dmc-humanoid-run-500k-5seed",
            "rep_h15": "replication-h1-slide-500k-5seed",
        }[phase]
        seed_count = 5 if phase in {"rep_dmc5", "rep_h15"} else 10
        specs = [(env_id, method, seed) for seed in range(seed_count)
                 for method in ("huber", "cat_huber", "cat_brier", "mean_ce", "p1_ce_aux")
                 if reusable_run(phase, env_id, method, seed) is None]
        steps, eval_frequency, save_frequency = 500_001, 50_000, 50_000
        policy_noise = 0.0
        python = PYTHON if phase in {"rep_dmc", "rep_dmc5"} else H1_PYTHON
        track = phase in {"rep_dmc", "rep_dmc5"}
    else:
        raise ValueError(phase)
    result = []
    for env_id, method, seed in specs:
        safe_env = env_id.replace("/", "_")
        label = f"{safe_env}__{method}__seed{seed}"
        command = [str(python), "-u", "train.py", "--env-id", env_id,
                   "--critic-variant", method, "--seed", str(seed),
                   "--total-timesteps", str(steps), "--num-envs", "8", "--gamma", "0.975",
                   "--v-min", "-10", "--v-max", "40", "--num-atoms", "51",
                   "--policy-noise", str(policy_noise), "--hl-gauss-sigma-bins", "0.75",
                   "--experiment-stage", stage, "--wandb-project-name", PROJECT,
                   "--track" if track else "--no-track", "--save-model", "--save-frequency", str(save_frequency),
                   "--eval-frequency", str(eval_frequency)]
        if phase in {"p_paths", "rep_dmc", "rep_h1", "rep_dmc5", "rep_h15"}:
            command.extend(("--auxiliary-loss-weight", "1.0"))
        result.append({"label": label, "env_id": env_id, "method": method,
                       "seed": seed, "stage": stage, "steps": steps, "command": command})
    return result


def is_complete(job):
    pattern = f"{job['stage']}__{job['env_id'].replace('/', '_')}__{job['method']}__seed{job['seed']}__*"
    candidates = list((ROOT / "outputs/checkpoints").glob(pattern))
    final_name = f"step_{job['steps']:09d}.pt"
    return any((candidate / final_name).is_file() for candidate in candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("e1", "e1_brier", "e2", "e1_h1", "e1_dmc_2m", "e1_h1_2m", "e3",
                                          "p_paths", "rep_dmc", "rep_h1", "rep_dmc5", "rep_h15"))
    parser.add_argument("--gpu", type=int, required=True, choices=(0, 1))
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    queue = jobs(args.phase)
    if args.dry_run:
        print(json.dumps(queue, indent=2))
        return
    if args.max_parallel < 1 or any(not Path(job["command"][0]).is_file() for job in queue):
        raise ValueError("max-parallel must be positive and selected Python must exist")
    out = ROOT / "outputs/launcher_logs" / f"factorial_{args.phase}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != queue:
            raise RuntimeError("Existing manifest differs; refusing to mix protocols")
    else:
        manifest.write_text(json.dumps(queue, indent=2))
    completed, pending = [], []
    for job in queue:
        (completed if is_complete(job) else pending).append(job)
    running, failed = {}, []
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
            (completed if code == 0 and is_complete(entry["job"]) else failed).append(entry["job"])
            del running[label]
            print(f"结束 {label} exit={code}", flush=True)
        # 任一 run 失败后保留未启动任务，避免环境/显存故障把整队列刷成失败。
        while pending and len(running) < args.max_parallel and not failed:
            job = pending.pop(0)
            handle = (out / f"{job['label']}.log").open("a")
            process = subprocess.Popen(job["command"], cwd=ROOT, env=env,
                                       stdout=handle, stderr=subprocess.STDOUT)
            running[job["label"]] = {"job": job, "process": process, "handle": handle}
            print(f"启动 {job['label']} gpu={args.gpu} pid={process.pid}", flush=True)
            time.sleep(20)  # 避免 JAX/MuJoCo 同时初始化形成显存峰值。
        state = {"phase": args.phase, "gpu": args.gpu, "total": len(queue),
                 "completed": [j["label"] for j in completed], "failed": [j["label"] for j in failed],
                 "pending": [j["label"] for j in pending],
                 "running": {label: e["process"].pid for label, e in running.items()},
                 "max_parallel": args.max_parallel, "updated_at": time.time()}
        temp = out / "state.tmp"
        temp.write_text(json.dumps(state, indent=2))
        temp.replace(out / "state.json")
        if failed and not running:
            print(f"{args.phase.upper()} 暂停：{len(failed)} 条失败，{len(pending)} 条未启动", flush=True)
            break
        if pending or running:
            time.sleep(5)
    print(f"{args.phase.upper()} 完成 {len(completed)}/{len(queue)}，失败 {len(failed)}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
