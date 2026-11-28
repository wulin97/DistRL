#!/usr/bin/env python3
"""SAC 第二 backbone 的运行矩阵（PROTOCOL.md）。由 experiments/online_tests/run_queue.py --jobs 读取。

阶段 1 的支撑与是否进入阶段 1，都由 decide_stage.py 按协议规则写入 STAGE_DECISION.json，这里自动读取，无需手改。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ENTRY = "train_sac.py"
COMMON = ["--num-envs", "8", "--eval-frequency", "50000", "--eval-episodes", "10", "--no-track"]
PILOT_SUPPORT = (-10.0, 40.0)
DECISION = Path(__file__).resolve().parent / "STAGE_DECISION.json"   # 由 decide_stage.py 按协议写出


def _job(stage, env_id, variant, seed, steps, support):
    lo, hi = support
    args = ["--critic-variant", variant, "--seed", str(seed), "--experiment-stage", stage, "--env-id", env_id,
            "--total-timesteps", str(steps), "--save-model", "--save-frequency", str((steps - 1) // 2),
            "--v-min", f"{lo:g}", "--v-max", f"{hi:g}", *COMMON]
    if os.environ.get("APPG_SMOKE"):
        args += ["--total-timesteps", "3000", "--learning-starts", "1000", "--eval-frequency", "1000",
                 "--eval-episodes", "1", "--save-frequency", "1000"]
    return {"id": f"{stage}__sac_{variant}__seed{seed}", "stage": stage, "variant": variant, "seed": seed,
            "env_id": env_id, "entry": ENTRY, "args": args}


TASKS = {"humanoid-walk": ("dm_control/humanoid-walk-v0", 500_001), "humanoid-run": ("dm_control/humanoid-run-v0", 500_001),
         "h1-walk": ("h1hand-walk-v0", 1_000_001), "h1-slide": ("h1hand-slide-v0", 1_000_001)}


def sac_pilot_jobs():
    return [_job(f"sac-pilot-{t}", TASKS[t][0], v, s, TASKS[t][1], PILOT_SUPPORT)
            for t in ("humanoid-walk", "h1-walk") for v in ("huber", "mean_ce", "c51") for s in range(3)]


def sac_stage1_jobs():
    if not DECISION.exists():
        raise FileNotFoundError("STAGE_DECISION.json 不存在：先完成试跑并运行 decide_stage.py")
    dec = json.loads(DECISION.read_text())
    if dec["decision"] != "go":
        raise RuntimeError("试跑判定为 stop：按协议不进入阶段 1")
    support = tuple(dec["stage1_support"])
    return [_job(f"sac-stage1-{t}", env, v, s, steps, support)
            for t, (env, steps) in TASKS.items() for v in ("huber", "mean_ce", "c51", "cat_brier") for s in range(5)]


PHASES = {"sac_pilot": sac_pilot_jobs, "sac_stage1": sac_stage1_jobs}

if __name__ == "__main__":
    for name, fn in PHASES.items():
        try:
            jobs = fn(); print(f"{name}: {len(jobs)} runs, e.g. {jobs[0]['id']}")
        except (FileNotFoundError, RuntimeError) as e:
            print(f"{name}: {e}")
