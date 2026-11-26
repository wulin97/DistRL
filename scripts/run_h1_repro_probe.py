#!/usr/bin/env python3
"""H1-Run C51 seed 2 的单 run 复现探针；确认轨迹后再决定是否铺开。"""
from __future__ import annotations

import sys

import argparse
import json
import os
from pathlib import Path
import subprocess
import time


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/launcher_logs/mechanism_gap3_h1_repro_local"
PYTHON = Path(os.environ.get("H1_PYTHON", sys.executable))
STAGE = "mechanism-gap3-h1-repro"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command = [
        str(PYTHON), "-u", "train.py", "--env-id", "h1hand-run-v0",
        "--critic-variant", "c51", "--seed", "2", "--total-timesteps", "2000001",
        "--num-envs", "8", "--gamma", "0.975", "--v-min", "-10", "--v-max", "40",
        "--num-atoms", "51", "--experiment-stage", STAGE,
        # humanoidbench 环境的 wandb.init 已在启动期异常；该探针用本地 TensorBoard。
        "--wandb-project-name", "return-decomp-mechanism-probes-v1",
        "--save-model", "--save-physics-state", "--save-frequency", "100000",
        "--eval-frequency", "100000",
    ]
    if args.dry_run:
        print(" ".join(command))
        return
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    OUT.mkdir(parents=True, exist_ok=True)
    # 独占清单阻止重复启动同一复现探针。
    with (OUT / "manifest.json").open("x") as handle:
        json.dump({"command": command, "gpu": args.gpu}, handle, indent=2)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        MUJOCO_EGL_DEVICE_ID=str(args.gpu),
        MUJOCO_GL="egl",
        JAX_PLATFORMS="cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
        OMP_NUM_THREADS="1",
    )
    with (OUT / "run.log").open("x") as handle:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT)
        state = {"status": "running", "pid": process.pid, "gpu": args.gpu,
                 "started_at": time.time()}
        (OUT / "state.json").write_text(json.dumps(state, indent=2))
        print(f"启动 H1 C51 seed 2 gpu={args.gpu} pid={process.pid}", flush=True)
        code = process.wait()
    state.update(status="completed" if code == 0 else "failed", exit_code=code,
                 ended_at=time.time())
    (OUT / "state.json").write_text(json.dumps(state, indent=2))
    print(f"H1 C51 seed 2 结束 exit={code}", flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
